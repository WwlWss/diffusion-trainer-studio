"""Export text-only, frozen Qwen3.5 features using an isolated local runtime."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mikazuki.anima_conditioning.encoder import NativeEncoder
from mikazuki.anima_conditioning.features import check_output, export_native, read_split
from mikazuki.anima_conditioning.local import check_native, environment, single_process
from mikazuki.anima_conditioning.qwen_loader import DTYPES, ENCODERS, LAYERS, NORMS


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def run(argv):
    parser = Parser(description=__doc__, allow_abbrev=False)
    for option in ("split", "out", "model"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--encoder-id", choices=ENCODERS, default=ENCODERS[0])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--embedding-device", default="cpu", help="cpu, same or tower device")
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="bf16")
    parser.add_argument("--layer", choices=LAYERS, type=int, default=32)
    parser.add_argument("--normalization", choices=NORMS, default=NORMS[0])
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Use 1 for export. Larger groups also probe batch drift until a mismatch. "
                             "Saved features always use unpadded single forwards.")
    parser.add_argument("--shard-size", type=int, default=128)
    args = parser.parse_args(argv)
    single_process()
    if args.batch_size < 1 or args.shard_size < 1:
        raise ValueError("batch and shard sizes must be positive")
    target = check_output(args.out)
    if (target.is_relative_to(args.model.resolve()) or target.is_relative_to(
            (args.split if args.split.is_dir() else args.split.parent).resolve())):
        raise ValueError("keep input directories read-only")
    read_split(args.split)
    encoder = NativeEncoder.from_local(
        args.model, encoder_id=args.encoder_id, revision=args.revision, device=args.device,
        embedding_device=args.embedding_device, dtype=args.dtype, layer=args.layer, normalization=args.normalization,
    )
    check_native(encoder.identity)
    env = environment(encoder.device)
    archive = export_native(args.split, target, encoder.identity, encoder.extract,
                            shard_size=args.shard_size, batch_size=args.batch_size)
    return dict(ok=True, encoder_id=archive["encoder_id"], split_id=archive["split_id"],
                rows=archive["rows"], unique=archive["unique"], diagnostics=encoder.diagnostics, environment=env)


def main(argv=None):
    try:
        result = run(argv)
    except Exception as exc:
        print(json.dumps(dict(ok=False, error=type(exc).__name__, message=str(exc)), ensure_ascii=False),
              file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
