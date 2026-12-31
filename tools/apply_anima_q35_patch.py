"""Fail-closed native conditioning on the pinned, isolated Stage 0 tree only."""

from __future__ import annotations

import hashlib
from pathlib import Path

from tools.apply_anima_qwen3_sd_scripts_patch import replace_once


def _section(text, start, end, body):
    if text.count(start) != 1 or text.count(end) != 1:
        raise RuntimeError(f"q35_native_v1 missing or ambiguous anchors: {start!r}, {end!r}")
    left = text.index(start)
    right = text.index(end, left)
    return text[:left] + body + text[right:]


def patch_anima_models(text: str) -> str:
    text = replace_once(text, "    LATENT_CHANNELS = 16\n",
                        "    LATENT_CHANNELS = 16\n    _dts_q35_native_v1 = True\n", "native interface")
    text = replace_once(text, "        self.num_blocks = num_blocks\n",
                        '''        if num_blocks != 40:
            raise ValueError("q35_native_v1 requires exactly 40 image blocks")
        self.num_blocks = num_blocks
''', "image depth")
    text = replace_once(text, "        t5_attn_mask: Optional[torch.Tensor] = None,\n",
                        "        t5_attn_mask: Optional[torch.Tensor] = None,\n        *, condition_type: str,\n",
                        "mini forward condition type")
    text = _section(text, "        # Run LLM adapter inside forward for correct DDP gradient synchronization",
                    "        x_B_T_H_W_D, rope_emb_L_1_1_D, extra_pos_emb = self.prepare_embedded_sequence(",
                    '''        crossattn_emb = self._preprocess_text_embeds(
            x_B_C_T_H_W, condition_type, crossattn_emb, t5_input_ids, t5_attn_mask, source_attention_mask
        )

''')
    return _section(text, "        **kwargs,\n    ) -> torch.Tensor:\n        context = self._preprocess_text_embeds",
                    "# LLM Adapter: Bridges Qwen3 embeddings to T5-compatible space",
                    '''        *, condition_type: str, **kwargs,
    ) -> torch.Tensor:
        if "t5_input_ids" in kwargs or "t5_attn_mask" in kwargs:
            if target_input_ids is not None or target_attention_mask is not None:
                raise ValueError("duplicate legacy conditioning inputs")
            target_input_ids = kwargs.pop("t5_input_ids", None)
            target_attention_mask = kwargs.pop("t5_attn_mask", None)
        return self.forward_mini_train_dit(
            x, timesteps, context, fps=fps, padding_mask=padding_mask,
            source_attention_mask=source_attention_mask, t5_input_ids=target_input_ids,
            t5_attn_mask=target_attention_mask, condition_type=condition_type, **kwargs,
        )

    def _preprocess_text_embeds(self, x, condition_type, context, target_ids, target_mask, source_mask):
        from mikazuki.anima_conditioning.runtime import route_condition
        return route_condition(self, x, condition_type, context, target_ids, target_mask, source_mask)


''')


def patch_anima_utils(text: str) -> str:
    # The original model loader is only for a full teacher. The native student
    # uses runtime.image_model to avoid loading the legacy vocabulary at all.
    text = _section(text, "    # Detect block.39 from the checkpoint", "    dit_config = {",
                    '''    from mikazuki.anima_conditioning.artifacts import inspect_base
    inspect_base(anima_models, dit_path)

''')
    return replace_once(text, '"num_blocks": 40 if is_2_9b else 28,', '"num_blocks": 40,', "teacher depth")


def patch_anima_train(text: str) -> str:
    # Keep this tree strictly separate from train(args), even for direct CLI
    # invocation. Neither importing the module nor forwarding features builds
    # the legacy dual tokenizer / four-element training tuple.
    text = replace_once(text, "import argparse\n", '''if __name__ == "__main__":
    raise SystemExit("q35_native_v1: use the independent Stage 0 tools, training is disabled")

import argparse
''', "Stage 0 CLI guard")
    return _section(text, "def train(args):\n", "def setup_parser() -> argparse.ArgumentParser:",
                    '''def train(args):
    raise ValueError("q35_native_v1: training is disabled in Stage 0")


def stage0_forward(model, x, timesteps, context, *, condition_type, padding_mask=None, **kwargs):
    if not isinstance(model, anima_models.Anima):
        raise ValueError("expected the staged Anima model")
    return model(x, timesteps, context, condition_type=condition_type, padding_mask=padding_mask, **kwargs)


''')


def patch_anima_lora(text: str) -> str:
    return replace_once(text, "import argparse\n",
                        'raise RuntimeError("q35_native_v1: LoRA training is disabled in Stage 0")\nimport argparse\n',
                        "Stage 0 LoRA guard")


_PATCHES = {
    "library/anima_models.py": patch_anima_models,
    "library/anima_utils.py": patch_anima_utils,
    "anima_train.py": patch_anima_train,
    "anima_train_network.py": patch_anima_lora,
}


def patch_files(tree: Path) -> dict[Path, str]:
    return {tree / name: patch((tree / name).read_text(encoding="utf-8")) for name, patch in _PATCHES.items()}


def staged_digests(tree: Path) -> dict[str, str]:
    return {name: hashlib.sha256((tree / name).read_bytes()).hexdigest() for name in _PATCHES}
