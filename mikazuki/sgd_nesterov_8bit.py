"""Component-only Nesterov update with bitsandbytes 0.46.0 momentum storage."""

import bitsandbytes as bnb
import torch

from mikazuki.optimizer_profiles import validate_sgd_nesterov_8bit_arguments


_BLOCK_SIZE = 256  # Optimizer1State.init_state allocates one absmax1 per 256 elements.
_STATE_FORMAT = "dts_nesterov_blockwise_v1"


class SGDNesterov8bit(bnb.optim.SGD8bit):
    """Keep the provider's state allocation, device handling and checkpoint loader."""

    def __init__(self, params, lr, **kwargs):
        validate_sgd_nesterov_8bit_arguments(kwargs)
        super().__init__(params, lr=lr, **kwargs)
        for group in self.param_groups:
            group["dts_nesterov_format"] = _STATE_FORMAT

    def validate_nesterov_checkpoint(self, state_dict):
        groups = state_dict.get("param_groups", ())
        if len(groups) != len(self.param_groups) or any(
            group.get("dts_nesterov_format") != _STATE_FORMAT for group in groups
        ):
            raise ValueError(
                "Incompatible SGDNesterov8bit checkpoint. Earlier DTS versions used "
                "plain momentum. Start with fresh optimizer state."
            )

    def load_state_dict(self, state_dict, move_to_device=True):
        self.validate_nesterov_checkpoint(state_dict)
        super().load_state_dict(state_dict, move_to_device=move_to_device)

    @torch.no_grad()
    def update_step(self, group, p, gindex, pindex):
        # SGD8bit.__init__ discards nesterov. Never invoke its momentum update.
        config = self.get_config(gindex, pindex, group)
        momentum, dampening = config["betas"]
        if (
            config["optim_bits"] != 8 or not config["block_wise"]
            or config["percentile_clipping"] != 100 or config["max_unorm"]
            or config["skip_zeros"] or dampening or not 0 < momentum < 1
        ):
            raise ValueError("Unsupported SGDNesterov8bit optimizer override.")
        if p.grad.is_sparse:
            raise ValueError("SGDNesterov8bit requires dense gradients.")

        state = self.state[p]
        buffer = state["state1"]
        quantized = p.numel() >= config["min_8bit_size"]
        expected_dtype = torch.uint8 if quantized else torch.float32
        if buffer.dtype != expected_dtype or buffer.shape != p.shape:
            raise ValueError("Invalid SGDNesterov8bit momentum state.")

        # Work on a private copy. Nesterov needs the effective gradient twice.
        grad = p.grad.to(dtype=torch.float32, memory_format=torch.contiguous_format, copy=True)
        if config["weight_decay"]:
            grad.add_(p, alpha=config["weight_decay"])

        if quantized:
            code, scales = state["qmap1"], state["absmax1"]
            blocks = (p.numel() + _BLOCK_SIZE - 1) // _BLOCK_SIZE
            if (
                code.shape != (256,) or scales.shape != (blocks,)
                or code.dtype != torch.float32 or scales.dtype != torch.float32
            ):
                raise ValueError("Invalid SGDNesterov8bit quantization metadata.")
            if state["step"]:
                velocity = bnb.functional.dequantize_blockwise(
                    buffer.contiguous(), absmax=scales, code=code, blocksize=_BLOCK_SIZE
                )
                velocity.mul_(momentum).add_(grad)
            else:
                velocity = grad.clone()
            # Quantize for the *next* step only. The current direction uses
            # v_t = mu * v_(t-1) + g_t before rounding.
            state["state1"], quant = bnb.functional.quantize_blockwise(
                velocity, code=code, blocksize=_BLOCK_SIZE
            )
            state["absmax1"] = quant.absmax
        else:
            velocity = buffer.mul_(momentum).add_(grad)

        grad.add_(velocity, alpha=momentum)
        p.add_(grad, alpha=-config["lr"])
        state["step"] += 1
