"""Full physical BF16 shape without a private 1.2 GiB tensor per synthetic tower."""
from types import SimpleNamespace

import torch

from mikazuki.anima_conditioning import var_tokens as vt
from tests.var_feature_fixture import SyntheticEncoder


class _SharedEncoder(SyntheticEncoder):
    def __init__(self, cap, offset):
        super().__init__(cap)
        # Advanced indexing creates a dense copy only for the requested positions.
        rows = torch.sin(torch.arange(248320, dtype=torch.float32) * 0.13) + offset
        weight = rows.to(torch.bfloat16)[:, None].expand(-1, vt.WIDTH)
        self.native = SimpleNamespace(table=SimpleNamespace(weight=weight))

    def encode(self, text, *, key="prompt"):
        row = super().encode(text, key=key)
        row["e"] = self.native.table.weight[row["ids"]].contiguous()
        return row


def encoder(cap=2048, *, offset=0):
    return _SharedEncoder(cap, offset)
