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


def example(output):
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
    (output / "visits.jsonl").write_bytes(raw)
    data = dict(format="dts.visit_plan", version=1, roots={"main": "./images"}, source_variant="1024",
                cycle_counts=[2, 2], visits="visits.jsonl", visits_sha256=sha256(raw).hexdigest())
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
    for token in re.finditer(r"(?<!\S)@[^,\r\n]+", text):
        tag = token.group().strip()
        if tag == "@_@" or not any(ch.isalnum() for ch in tag[1:]):
            continue
        left, right = text[:token.start()], text[token.start() + len(tag):]
        if right.startswith(","):
            right = right[1:].lstrip()
        else:
            left = left.rstrip().removesuffix(",")
        yield left + right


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
        print(example(args.directory))
        return
    cfg = {}
    if args.config:
        import toml
        for name, value in toml.load(args.config).items():
            if isinstance(value, dict):
                cfg.update(value)
            else:
                cfg[name] = value
    if "visit_plan_config" in cfg and Path(cfg["visit_plan_config"]).resolve() != args.manifest.resolve():
        parser.error("visit_plan_config and manifest do not refer to the same plan")
    cfg.update(visit_plan_config=str(args.manifest))
    if args.command == "check":
        cfg["world_size"] = args.world_size
        result = preflight(cfg, args.backend, inspect_images=not args.metadata_only)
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
