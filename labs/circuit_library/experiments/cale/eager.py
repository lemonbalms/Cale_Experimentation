"""Scoped eager-mode instrumentation for Qwen4 text experts, batch size one."""

from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

import torch
import torch.nn.functional as F


def _routed(
    module, layer, keep, meter, prefix, hidden_states, top_k_index, top_k_weights
):
    """Preserve the HF eager expert order and intercept the SwiGLU intermediate."""
    output = torch.zeros_like(hidden_states)
    for expert in top_k_index.unique(sorted=True).tolist():
        if expert == module.num_experts:
            continue
        if not 0 <= expert < module.num_experts:
            raise ValueError("invalid expert ID")
        slots, tokens = torch.where(top_k_index.T == expert)
        weights = top_k_weights[tokens, slots]
        projection = F.linear(hidden_states[tokens], module.gate_up_proj[expert])
        gate, up = projection.chunk(2, dim=-1)
        z = module.act_fn(gate) * up
        if meter is not None:
            generated = tokens >= prefix
            meter.add(layer, expert, z[generated], weights[generated])
        if keep is not None:
            z = z * keep[expert]
        weighted = F.linear(z, module.down_proj[expert]) * weights[:, None]
        output.index_add_(0, tokens, weighted.to(dtype=output.dtype))
    return output


@contextmanager
def instrument(experts, *, keep=None, meter=None, prefix=0):
    """Temporarily instrument a private model. Replay omits EOS and padding."""
    if (meter is None) == (keep is None):
        raise ValueError("choose exactly one of trace collection or masking")
    if prefix < 0 or (prefix and meter is None):
        raise ValueError("prefix is only for excluding prompt tokens from a trace")
    if keep is not None:
        keep = torch.as_tensor(keep)
        if keep.dtype != torch.bool:
            raise ValueError("channel mask must be boolean")
    shape = meter.shape if meter is not None else keep.shape
    if len(shape) != 3 or len(experts) != shape[0]:
        raise ValueError("layer count mismatch")
    with ExitStack() as stack:
        for layer, module in enumerate(experts):
            if module.training or module.down_proj.device.type == "meta":
                raise ValueError("requires resident experts in eval mode")
            e, d, channels = module.down_proj.shape
            if (e, channels) != tuple(shape[1:]) or module.gate_up_proj.shape != (
                e,
                2 * channels,
                d,
            ):
                raise ValueError("expert weight shape mismatch")
            local = (
                keep[layer].to(module.down_proj.device) if keep is not None else None
            )
            fn = partial(_routed, module, layer, local, meter, prefix)
            # Keep Accelerate's device dispatch wrapper intact when installed.
            name = "_old_forward" if hasattr(module, "_hf_hook") else "forward"
            stack.enter_context(patch.object(module, name, fn))
        yield
