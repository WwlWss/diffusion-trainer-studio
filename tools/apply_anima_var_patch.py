"""Materialize variable native conditioning on the isolated Anima runtime only."""

from __future__ import annotations

import hashlib
from pathlib import Path

from tools.apply_anima_qwen3_sd_scripts_patch import replace_once


_MODEL = "library/anima_models.py"


def _section(text: str, start: str, end: str, replacement: str) -> str:
    if text.count(start) != 1 or text.count(end) != 1:
        raise RuntimeError("q35_native_var_v1 requires unique Anima source anchors")
    left = text.index(start)
    return text[:left] + replacement + text[text.index(end, left):]


def patch_anima_models(text: str) -> str:
    """Keep the image sequence, spatial mask and block checkpoint paths intact."""
    text = replace_once(
        text, "from library import custom_offloading_utils, attention\n",
        """from library import custom_offloading_utils, attention
from mikazuki.anima_conditioning.var_model import grouped_cross_attention, route_condition
""", "variable text helpers",
    )
    text = replace_once(
        text, "    LATENT_CHANNELS = 16\n",
        "    LATENT_CHANNELS = 16\n    _dts_q35_native_var_v1 = True\n", "variable interface",
    )
    text = replace_once(
        text, "        self.num_blocks = num_blocks\n",
        """        if num_blocks != 40:
            raise ValueError("q35_native_var_v1 requires 40 image blocks")
        self.num_blocks = num_blocks
""", "variable image depth",
    )
    # This exact call is in Block._forward, also used during recomputation.
    text = replace_once(
        text, '''            self.cross_attn(
                rearrange(normalized_x, "b t h w d -> b (t h w) d"),
                attn_params,
                crossattn_emb,
''', '''            grouped_cross_attention(
                self.cross_attn, rearrange(normalized_x, "b t h w d -> b (t h w) d"),
                attn_params,
                crossattn_emb,
''', "variable cross-attention",
    )
    text = _section(
        text, "    def forward_mini_train_dit(\n",
        "        x_B_T_H_W_D, rope_emb_L_1_1_D, extra_pos_emb = self.prepare_embedded_sequence(",
        '''    def forward_mini_train_dit(
        self, x_B_C_T_H_W, timesteps_B_T, crossattn_emb, fps=None, padding_mask=None,
        *, condition_type, **kwargs,
    ):
        if kwargs:
            raise ValueError("q35_native_var_v1 does not accept legacy or extra conditioning inputs")
        crossattn_emb = route_condition(self, x_B_C_T_H_W, condition_type, crossattn_emb)

''',
    )
    return _section(
        text, "    def forward(\n        self,\n        x: torch.Tensor,\n        timesteps: torch.Tensor,",
        "# LLM Adapter: Bridges Qwen3 embeddings to T5-compatible space",
        '''    def forward(self, x, timesteps, context, fps=None, padding_mask=None, *, condition_type, **kwargs):
        return self.forward_mini_train_dit(
            x, timesteps, context, fps=fps, padding_mask=padding_mask, condition_type=condition_type, **kwargs
        )


''',
    )


def patch_files(tree: Path) -> dict[Path, str]:
    path = tree / _MODEL
    return {path: patch_anima_models(path.read_text(encoding="utf-8"))}


def staged_digests(tree: Path) -> dict[str, str]:
    return {_MODEL: hashlib.sha256((tree / _MODEL).read_bytes()).hexdigest()}
