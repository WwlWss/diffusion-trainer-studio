"""Scoped math SDPA for admitted SD3.5 Medium Component Full-BF16 runs."""
from contextlib import contextmanager

import torch


def enable_reproducible_attention(mmdit):
    """Configure only this model, including all additional image self-attention calls."""
    blocks = mmdit.joint_blocks
    extra = [i for i, block in enumerate(blocks) if block.x_block.x_block_self_attn]
    if mmdit.model_type != "5-medium" or len(blocks) != 24 or extra != list(range(13)):
        raise ValueError("sd3_reproducible requires an SD3.5 Medium MMDiT.")
    if any(block.mode != "torch" for block in blocks):
        raise ValueError("sd3_reproducible requires torch SDPA for every MMDiT attention.")
    for block in blocks:
        block.sd3_reproducible = True


@contextmanager
def math_sdpa_scope():
    """Require exclusive math dispatch for one MMDiT SDPA call, with no retry."""
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel(SDPBackend.MATH):
            cuda = torch.backends.cuda
            if (
                cuda.math_sdp_enabled() is not True
                or cuda.flash_sdp_enabled() is not False
                or cuda.mem_efficient_sdp_enabled() is not False
                or cuda.cudnn_sdp_enabled() is not False
            ):
                raise RuntimeError("Could not isolate the math SDPA backend.")
            yield
    except torch.OutOfMemoryError as exc:
        raise torch.OutOfMemoryError(
            "sd3_reproducible MMDiT math SDPA ran out of memory. Free GPU memory or use a larger GPU "
            "and restart with the same mode. No other backend was attempted."
        ) from exc
    except (ImportError, AttributeError, TypeError, RuntimeError) as exc:
        raise RuntimeError(
            f"sd3_reproducible requires exclusive MMDiT math SDPA. Check the pinned PyTorch installation. "
            f"No fallback was attempted. {exc}"
        ) from exc
