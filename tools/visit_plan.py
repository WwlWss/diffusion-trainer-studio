"""Offline inspection of public DTS visit plans, using the actual backend input paths."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

from mikazuki.visit_plan import preflight, fingerprint, validate_config

ROOT = Path(__file__).resolve().parents[1]


def example(output, *, component_ddp=False):
    from PIL import Image
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    Image.new("RGB", (128, 128), (70, 130, 230)).save(output / "images" / "a.png")
    (output / "images" / "a.txt").write_text("intentionally unused", encoding="utf-8")
    rows = []
    for cycle, pair in enumerate((("score 8, best quality, sky, @demo", "best quality, sky"),
                                  ("score 8, best quality, sky", "best quality, sky, @demo")), 1):
        for pos, caption in enumerate(pair):
            rows.append(dict(cycle=cycle, pos=pos, root="main", image="a.png", caption=caption))
    raw = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode()
    data = dict(format="dts.visit_plan", version=1, roots={"main": "./images"}, source_variant="1024",
                cycle_counts=[2, 2], visits="visits.jsonl", visits_sha256=sha256(raw).hexdigest())
    if component_ddp:
        import toml
        from mikazuki.parameter_policy import canonicalize_parameter_policy, serialize_parameter_policy
        from mikazuki.parameter_policy_editor import normalize_parameter_policy_editor_state

        # A tiny dataset for offline budgeting. No model paths or host GPU IDs.
        (output / "second").mkdir()
        Image.new("RGB", (192, 128), (100, 140, 210)).save(output / "second" / "a.png")
        data.update(version=2, source_variant="mixed", root_variants={"main": "1024", "second": "1536"})
        data["roots"]["second"] = "./second"
        for row in rows:
            if row["pos"] == 1:
                row.update(root="second", caption=row["caption"] + ", @_@")
        raw = b"".join((json.dumps(r) + "\n").encode() for r in rows)
        data["visits_sha256"] = sha256(raw).hexdigest()
        preset = toml.load(ROOT / "config/presets/component-anima-finetune-muon.toml")["data"]
        normalize_parameter_policy_editor_state(preset)
        policy = canonicalize_parameter_policy(dict(optimizer_profiles=preset["parameter_policy_profiles"],
                                                    components=preset["parameter_policy_components"]))
        name, content = serialize_parameter_policy(policy)
        sidecar = output / Path(name).name
        sidecar.write_bytes(content.encode("utf-8"))
        cfg = dict(visit_plan_config=(output / "plan.json").as_posix(), parameter_policy_config=sidecar.as_posix(),
                   resolution="1536", enable_bucket=True, bucket_no_upscale=True, bucket_reso_steps=32,
                   min_bucket_reso=32, max_bucket_reso=2048, seed=4, train_batch_size=1,
                   gradient_accumulation_steps=2, gradient_checkpointing=True, mixed_precision="bf16",
                   lr_scheduler="linear", save_state=True, save_every_n_steps=1)
        (output / "train.toml").write_text(toml.dumps(cfg), encoding="utf-8")
    (output / "visits.jsonl").write_bytes(raw)
    (output / "plan.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return output / "plan.json"


class Boundary:
    """Inspect tokens before the text encoder. Load only one backend per Python process."""

    def __init__(self, backend, config):
        from mikazuki.visit_plan_runtime import VisitRuntime
        self.anima = backend == "anima-finetune"
        self.args = args = SimpleNamespace(**config)
        self.limits = {}
        if self.anima:
            from mikazuki.anima_runtime import materialize_anima_runtime_tree
            tree = materialize_anima_runtime_tree(("visit_plan",), source_dir=ROOT / "sd-scripts",
                                                  cache_root=ROOT / "config/autosave/trainer-cache")
            sys.path.insert(0, str(tree))
            import anima_train
            from library.strategy_base import TokenizeStrategy
            self.limits = dict(qwen3=config.get("qwen3_max_token_length") or 512,
                               t5=config.get("t5_max_token_length") or 512)
            self.strategy = anima_train.build_visit_tokenizer(args)
            TokenizeStrategy.set_strategy(self.strategy)
            self.tokenizers = dict(qwen3=self.strategy.qwen3_tokenizer, t5=self.strategy.t5_tokenizer)
            self.runtime = anima_train.build_visit_runtime(args)
            self.runtime.dataset.set_current_strategies()
        else:
            sys.path.insert(0, str(ROOT / "scripts/stable"))
            from library import train_util, sdxl_train_util
            args.tokenizer_cache_dir = config.get("tokenizer_cache_dir")
            tokens = sdxl_train_util.load_tokenizers(args)
            self.tokenizers = dict(zip(("clip_l", "clip_bigG"), tokens))
            self.limits = dict.fromkeys(self.tokenizers, config.get("max_token_length") or 75)
            self.runtime = VisitRuntime(args, backend, dataset_module=train_util, tokenizer=tokens)
        self.dataset = self.runtime.dataset
        self.plan = self.runtime.plan

    def _anima_inputs(self, tensors):
        result = {}
        for name, ids, mask in (("qwen3", *tensors[:2]), ("t5", *tensors[2:])):
            active = mask[0].bool()
            result[name] = dict(input_ids=ids[0][active].tolist(), attention_mask=mask[0][active].tolist())
        return result

    def encode(self, text):
        if self.anima:
            return self._anima_inputs(self.strategy.tokenize(text))
        return {k: dict(input_ids=self.dataset.base.get_input_ids(text, tok).tolist())
                for k, tok in self.tokenizers.items()}

    def capture(self, index):
        batch = self.dataset.read([index])
        if self.anima:
            tokens = self._anima_inputs(batch["input_ids_list"])
        else:
            tokens = {k: dict(input_ids=batch[field][0].tolist())
                      for k, field in zip(self.tokenizers, ("input_ids", "input_ids2"))}
        return dict(caption=batch["captions"][0], tokens=tokens, cache_mode="off")

    def unbounded(self, name, text):
        return self.tokenizers[name](text, add_special_tokens=self.anima, truncation=False,
                                     padding=False, verbose=False)["input_ids"]


def artist_edits(text):
    """Produce counterfactual probes only. Never pass edits into a training batch."""
    for token in re.finditer(r"(?<![^\s,])@[^,\r\n]+", text):
        tag = token.group().strip()
        if tag == "@_@" or not any(ch.isalnum() for ch in tag[1:]):
            continue
        # Keep punctuation and whitespace byte-for-byte. A visible comma
        # before a fully truncated tag must not count as artist evidence.
        yield text[:token.start()] + text[token.start() + len(tag):]


class Statistics:
    def __init__(self, boundary):
        self.boundary = boundary
        self.groups = defaultdict(dict)
        self.inputs = {}
        self.counters = Counter()
        self.branches = {name: Counter() for name in boundary.tokenizers}

    def observe(self, index, sample):
        v = self.boundary.plan[index]
        tokens = sample["tokens"]
        sig = tuple(fingerprint(tokens[name]) for name in self.branches)
        full = fingerprint([sample["caption"], sig])
        if sample["caption"] != v.caption:
            self.counters["text_mismatches"] += 1
        if index in self.inputs:
            self.counters["repeat_drift"] += self.inputs[index] != full
            return
        self.inputs[index] = full
        self.groups[v.root, v.image][sha256(v.caption.encode()).digest()] = sig
        if tokens != self.boundary.encode(v.caption):
            self.counters["token_mismatches"] += 1
        edits = list(artist_edits(v.caption))
        self.counters["artist_visits"] += bool(edits)
        changed = self.boundary.encode(edits[0]) if len(edits) == 1 else None
        for name, counts in self.branches.items():
            original = self.boundary.unbounded(name, v.caption)
            limit = self.boundary.limits[name]
            counts["truncated"] += len(original) > limit
            counts["max_observed"] = max(counts["max_observed"], len(original))
            if not edits:
                continue
            if changed is None:
                counts["artist_uncertain"] += 1
            elif tokens[name] != changed[name]:
                counts["artist_visible"] += 1
            elif len(original) > limit and original != self.boundary.unbounded(name, edits[0]):
                counts["artist_truncated"] += 1
            else:
                counts["artist_uncertain"] += 1

    def report(self):
        groups = [list(rows.values()) for rows in self.groups.values() if len(rows) > 1]
        both = sum(len(set(g)) < len(g) for g in groups)
        branches = {}
        for j, (name, counts) in enumerate(self.branches.items()):
            limit = self.boundary.limits[name]
            branches[name] = dict(tokenizer=type(self.boundary.tokenizers[name]).__name__, max_length=limit,
                                  blocks=1 if self.boundary.anima else limit // 75,
                                  collapsed_pages=sum(len({s[j] for s in g}) < len(g) for g in groups),
                                  **{k: counts[k] for k in ("truncated", "max_observed", "artist_visible",
                                                            "artist_uncertain", "artist_truncated")})
        return dict(stage="trainer_input", visits=len(self.inputs), pages=len(self.groups),
                    distinct_text_pages=len(groups), page_text_combinations=sum(map(len, self.groups.values())),
                    collapsed_pages_all_branches=both, branches=branches,
                    warnings=["Different texts have identical effective inputs; compare token limits."]
                    if any(b["collapsed_pages"] for b in branches.values()) else [],
                    cache_mode="off", encoded_vectors_checked=False, training_run=False,
                    **{k: self.counters[k] for k in ("text_mismatches", "repeat_drift", "token_mismatches", "artist_visits")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    demo = actions.add_parser("example")
    demo.add_argument("directory", type=Path)
    demo.add_argument("--component-ddp", action="store_true", help="Create a synthetic v2 plan, TOML and policy")
    for action in ("check", "diagnose"):
        p = actions.add_parser(action)
        p.add_argument("manifest", type=Path)
        p.add_argument("--backend", choices=("anima-finetune", "sdxl-finetune"), default="anima-finetune")
        p.add_argument("--config", type=Path, help="Effective trainer TOML (optional)")
        p.add_argument("--out", type=Path)
        if action == "check":
            p.add_argument("--metadata-only", action="store_true")
            p.add_argument("--world-size", type=int, default=1)
        else:
            p.add_argument("--max-token-length", type=int, choices=(75, 150, 225))
            p.add_argument("--pages", type=int, default=128, help="First N image identities, all their visits")
    args = parser.parse_args()
    if args.command == "example":
        print(example(args.directory, component_ddp=args.component_ddp))
        return
    cfg = {}
    if args.config:
        import toml
        raw = toml.load(args.config)
        for name, value in raw.items():
            if isinstance(value, dict):
                cfg.update(value)
            else:
                cfg[name] = value
        if cfg.get("parameter_policy_config") and any(isinstance(v, dict) for v in raw.values()):
            parser.error("Component requires flat Trainer TOML.")
        if (args.command == "check" and args.world_size > 1 and cfg.get("parameter_policy_config")
                and not cfg.get("visit_plan_config")):
            parser.error("Component DDP requires visit_plan_config in the effective TOML.")
    if "visit_plan_config" in cfg and Path(cfg["visit_plan_config"]).resolve() != args.manifest.resolve():
        parser.error("visit_plan_config and manifest do not refer to the same plan")
    cfg.update(visit_plan_config=str(args.manifest))
    if args.command == "check":
        if args.world_size < 1:
            parser.error("--world-size must be positive")
        from mikazuki.anima_ddp_admission import LAUNCHER_FIELDS, anima_ddp_blockers

        declared = sorted(key for key in cfg if key.lower() in LAUNCHER_FIELDS)
        if declared:
            parser.error(f"Remove {', '.join(declared)} from trainer TOML and use --world-size.")
        policy_path = cfg.get("parameter_policy_config")
        if cfg.get("optimization_mode") == "component" and not policy_path:
            parser.error("Component check requires an effective TOML with parameter_policy_config.")
        admission = "data_only"
        if policy_path and args.world_size > 1:
            from mikazuki.parameter_policy import load_parameter_policy_sidecar, parameter_policy_runtime_blockers

            policy, _ = load_parameter_policy_sidecar(policy_path)
            problems = anima_ddp_blockers(
                policy, train_type=args.backend, effective_config=cfg, world_size=args.world_size,
            )
            problems.extend(parameter_policy_runtime_blockers(
                policy, train_type=args.backend, effective_config=cfg,
                integrated_train_types={"anima-finetune"}, require_assets=False,
            ))
            if problems:
                parser.error("\n".join(dict.fromkeys(problems)))
            admission = "component_ddp_config_only"
        cfg["world_size"] = args.world_size
        result = preflight(cfg, args.backend, inspect_images=not args.metadata_only)
        result.update(world_size=args.world_size, admission=admission, runtime_verified=False, training_run=False)
    else:
        if args.pages < 1:
            parser.error("--pages must be positive")
        if args.max_token_length:
            cfg["max_token_length"] = args.max_token_length
        cfg.pop("resume", None)
        validate_config(cfg, args.backend)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="-1")
        boundary = Boundary(args.backend, cfg)
        stats = Statistics(boundary)
        pages, selected = set(), []
        for i, visit in enumerate(boundary.plan):
            key = visit.root, visit.image
            if key in pages or len(pages) < args.pages:
                pages.add(key)
                selected.append(i)
        for order in (selected, reversed(selected)):
            for i in order:
                stats.observe(i, boundary.capture(i))
        result = stats.report()
    report = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            f.write(report + "\n")
    print(report)
    if any(result.get(name, 0) for name in ("text_mismatches", "repeat_drift", "token_mismatches")):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
