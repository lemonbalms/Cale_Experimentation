"""Use native Transformers MoE kernels and intervene only after the gate."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch


def _bind(module, number, keep, meter, prefix):
    import torch
    from transformers.integrations.moe import (
        batched_mm_experts_forward,
        grouped_mm_experts_forward,
    )

    if module._is_expert_parallel or not module.has_gate:
        raise ValueError("expected unsharded gated experts")
    original_gate = module._apply_gate
    shape = (module.num_experts, module.down_proj.shape[-1])
    if keep is not None:
        keep = torch.as_tensor(
            keep[number], device=module.down_proj.device, dtype=torch.bool
        )
        if tuple(keep.shape) != shape:
            raise ValueError("incorrect per-layer mask")
    state = None

    def gate(projection):
        nonlocal state
        z = original_gate(projection)
        routes, weights, grouped = state
        state = None
        ids = routes.flatten()
        if z.shape != (ids.numel(), shape[1]):
            raise ValueError("unexpected gate shape")
        # Match the pinned Transformers grouped_mm sort exactly. batched_mm
        # retains the original token-major, then top-k order.
        if grouped:
            ids, perm = ids.sort()
        if keep is not None:
            return z * keep[ids]
        if meter is not None:
            count = routes.size(-1)
            offset = count * prefix
            if grouped:
                use = perm >= offset
                positions = perm[use]
                ids, z_selected = ids[use], z[use]
                route = weights.flatten()[positions]
            else:
                ids, z_selected, route = (
                    ids[offset:],
                    z[offset:],
                    weights.flatten()[offset:],
                )
            # Group by expert in a fixed order for reproducible reductions.
            order = ids.argsort(stable=True)
            ordered = ids[order]
            sizes = torch.bincount(ordered, minlength=shape[0]).tolist()
            acts = z_selected[order]
            scales = route[order]
            lo = 0
            for expert, n in enumerate(sizes):
                if n:
                    meter.add(number, expert, acts[lo : lo + n], scales[lo : lo + n])
                    lo += n
        return z

    def forward(hidden_states, top_k_index, top_k_weights):
        nonlocal state
        grouped = hidden_states.shape[0] > 32
        kernel = grouped_mm_experts_forward if grouped else batched_mm_experts_forward
        if keep is None and meter is None:
            return kernel(module, hidden_states, top_k_index, top_k_weights)
        state = (top_k_index, top_k_weights, grouped)
        try:
            out = kernel(module, hidden_states, top_k_index, top_k_weights)
            if state is not None:
                raise RuntimeError("gate hook was bypassed")
            return out
        finally:
            state = None

    return forward, gate


@contextmanager
def native(experts, *, keep=None, meter=None, prefix=0):
    """Private eval model only. Routing is untouched. Restore on every exit."""
    if keep is not None and meter is not None or prefix and meter is None or prefix < 0:
        raise ValueError("invalid measurement or mask")
    if keep is not None and len(keep) != len(experts):
        raise ValueError("wrong number of layers")
    with ExitStack() as stack:
        for number, module in enumerate(experts):
            if module.training:
                raise ValueError("requires eval mode")
            forward, gate = _bind(module, number, keep, meter, prefix)
            # Accelerate's device-transfer hook wraps _old_forward.
            key = "_old_forward" if hasattr(module, "_hf_hook") else "forward"
            stack.enter_context(patch.object(module, key, forward))
            if keep is not None or meter is not None:
                stack.enter_context(patch.object(module, "_apply_gate", gate))
        yield
