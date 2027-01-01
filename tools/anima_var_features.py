"""Offline stage 1 feature operations. No subcommand enters training.

Without --config, check reads only the Visit Plan and three tokenizer files.
A training TOML opts into image-aware scheduling for an exact budget estimate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sqlite3
import sys

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mikazuki.anima_conditioning import qwen_loader
from mikazuki.anima_conditioning.local import single_process
from mikazuki.anima_conditioning.var_features import (
    FeatureStore, PreflightFailed, export_features, storage_report,
)
from mikazuki.anima_conditioning.var_scan import check_plan
from mikazuki.anima_conditioning.var_tokens import CAP, VariableEncoder, snapshot_tokenizer, validate_cap
from mikazuki.visit_plan import VisitPlan


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError("invalid options, see --help")


def _options(argv):
    parser = Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("check", "extract", "verify"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--model", type=Path, help="local Base snapshot (check requires metadata only)")
    parser.add_argument("--cap", type=int, help="including EOS, default 2048")
    parser.add_argument("--manifest", type=Path, help="feature manifest file for extract or verify")
    parser.add_argument("--layout", choices=("v1", "shared-e"),
                        help="check/extract default to v1. Verify detects the layout unless explicitly required.")
    parser.add_argument("--config", type=Path, help="optional training TOML, enables image-aware scheduling")
    parser.add_argument("--world-size", type=int, default=1, help="budget topology for --config")
    parser.add_argument("--device")
    parser.add_argument("--embedding-device", choices=("cpu", "same"))
    parser.add_argument("--dtype", choices=("bf16", "fp32"),
                        help="check/extract precision, default bf16. Shared E requires bf16.")
    keys = [item.split("=", 1)[0] for item in argv if item.startswith("--")]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate CLI option")
    args = parser.parse_args(argv)
    if (args.action == "verify") != (args.model is None):
        raise ValueError("use --model for check and extract only")
    if (args.action == "check") != (args.manifest is None):
        raise ValueError("use --manifest for extract and verify only")
    if args.action != "extract" and (args.device or args.embedding_device):
        raise ValueError("device options are only for extraction")
    if args.action == "verify" and args.dtype:
        raise ValueError("verify reads dtype from the manifest")
    if args.layout == "shared-e" and args.dtype == "fp32":
        raise ValueError("--layout shared-e requires --dtype bf16")
    if args.world_size < 1 or (not args.config and "--world-size" in keys):
        raise ValueError("--world-size must be positive and accompanied by --config")
    return args


def _budget(args):
    if not args.config:
        return validate_cap(CAP if args.cap is None else args.cap), None
    from mikazuki.anima_conditioning.var_schedule import budget
    from mikazuki.anima_var_config import normalize_var_config

    try:
        import tomllib as toml
    except ImportError:
        import tomli as toml
    raw = toml.loads(args.config.read_text("utf-8-sig"))
    if any(isinstance(v, dict) for v in raw.values()):
        raise ValueError("--config expects a flat training TOML")
    cfg = normalize_var_config(raw)
    if Path(cfg["visit_plan_config"]).resolve() != args.plan.resolve():
        raise ValueError("--plan differs from visit_plan_config")
    if args.manifest and Path(cfg["q35_feature_manifest"]).resolve() != args.manifest.resolve():
        raise ValueError("--manifest differs from q35_feature_manifest")
    cap = cfg["q35_max_tokens"]
    if args.cap is not None and cap != args.cap:
        raise ValueError("--cap differs from q35_max_tokens")
    return cap, budget(dict(cfg, world_size=args.world_size))


def _runtime_versions():
    import tokenizers
    import torch
    import transformers

    return dict(torch=str(torch.__version__), tokenizers=tokenizers.__version__,
                transformers=transformers.__version__)


def _verify_reuse(model, identity):
    # The store validates the pinned policy and snapshot_tokenizer the metadata.
    # An extract retry also promises the same weights and extraction environment.
    # Hash the snapshot without creating a second tower or requiring CUDA.
    if any(identity[name] != value for name, value in _runtime_versions().items()):
        raise ValueError("existing immutable manifest uses another extraction environment")
    files, mapping = qwen_loader._weight_files(model)
    index = [model / "model.safetensors.index.json"] if mapping is not None else []
    if qwen_loader._group_hash(files + index) != identity["weights_sha256"]:
        raise ValueError("existing immutable manifest uses different weights")


def run(argv):
    args = _options(argv)
    single_process()
    cap, required = _budget(args)
    layout = args.layout or "v1"
    dtype = args.dtype or "bf16"
    extraction = {}
    with VisitPlan(args.plan) as plan:
        if args.action == "verify":
            with FeatureStore(args.manifest, plan, cap=cap, required=required, layout=args.layout) as store:
                header, scan = store.header, store.scan
                layout, dtype = store.layout, store.identity["dtype"]
        else:
            tokenizer = snapshot_tokenizer(args.model, cap)
            if args.action == "check":
                scan = check_plan(plan, tokenizer, required=required)
                if not scan["ok"]:
                    raise PreflightFailed(scan)
            else:
                dest = args.manifest.resolve()
                if (dest.is_relative_to(args.model.resolve()) or dest in (plan.path, plan.manifest)
                        or any(dest.is_relative_to(root) for root in plan.roots.values())):
                    raise ValueError("keep feature output outside snapshot and image roots")

                loaded = False

                def factory():
                    nonlocal loaded
                    loaded = True
                    return VariableEncoder.from_local(
                        args.model, cap=cap, device=args.device or "cuda",
                        embedding_device=args.embedding_device or "cpu", dtype=dtype,
                    )

                header = export_features(args.manifest, plan, tokenizer, factory, required=required,
                                         layout=layout, dtype=dtype, report=extraction)
                if header["identity"]["dtype"] != dtype:
                    raise ValueError("existing immutable manifest uses another dtype")
                if not loaded:
                    _verify_reuse(args.model, header["identity"])
                scan = header["scan"]
        # Storage choices and this invocation's cache hits do not change the
        # scanner's result or the immutable manifest and checkpoint digests.
        shared = layout == "shared-e"
        reused = True if shared and args.action == "verify" else extraction.get("table_reused")
        result = dict(scan, action=args.action, layout=layout,
                      storage=storage_report(scan, layout, dtype,
                                             table_verified=shared and args.action != "check",
                                             table_reused=reused))
        if shared and args.action == "extract":
            result["extraction"] = extraction
        if args.action != "check":
            result.update(encoder_id=header["encoder_id"], digest=header["digest"], dtype=header["identity"]["dtype"])
            result["verified"] = dict(scan["verified"], features=True)
        if args.config:
            result["verified"] = dict(result["verified"], image_metadata=True, buckets=True)
        return result


def main(argv=None):
    code = 0
    try:
        data = run(sys.argv[1:] if argv is None else argv)
    except PreflightFailed as exc:
        data, code = exc.scan, 3
    except (OSError, ValueError, RuntimeError, TypeError, LookupError, sqlite3.Error,
            ImportError, OverflowError, AttributeError) as exc:
        # Keep shared reports free of arbitrary input values, captions and local paths.
        msg = str(exc)
        if isinstance(exc, OSError) or "/" in msg or "\\" in msg or len(msg) > 256:
            msg = "invalid input, destination or unreadable archive"
        elif msg.startswith("Visit Plan"):
            key = re.search(r"\(\d+, \d+\)", msg)
            msg = "invalid Visit Plan" + (f" at {key.group()}" if key else "")
        data, code = dict(ok=False, error=type(exc).__name__, message=msg), 2
    print(json.dumps(data, ensure_ascii=False, allow_nan=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
