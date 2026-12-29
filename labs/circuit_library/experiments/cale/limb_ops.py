"""Recover all five realized operands in decoder block 24 in native precision."""

import torch

from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check
from experiments.cale.write24_gpu import write

U = 55
TAGS = ("r", "a", "g", "e", "h")


def join(parts):
    r, a, g, e, h = parts
    return (r + write(a, g)) + write(e, h)


def select(left, right, mask):
    check(
        type(mask) is int and 0 <= mask < 32 and len(left) == len(right) == 5,
        "factor code",
    )
    return tuple(right[i] if mask & (1 << i) else left[i] for i in range(5))


def capture(layer, b, x):
    check(
        layer.layer_type == "linear_attention"
        and layer.ple is None
        and x.shape[:2] == (1, 94),
        "layout",
    )
    saved = {}

    def take(name):
        def hook(mod, args, out):
            check(name not in saved, "repeated component")
            saved[name] = out

        return hook

    hooks = []
    try:
        for key, module in (
            ("pre", layer.attn_hyper_connection),
            ("a", layer.linear_attn),
            ("post", layer.mlp_hyper_connection),
            ("e", layer.mlp),
        ):
            hooks.append(module.register_forward_hook(take(key)))
        z = st.forward(layer, b, x)
    finally:
        for hook in hooks:
            hook.remove()
    _, r, g = saved["pre"]
    _, mid, h = saved["post"]
    parts = (r, saved["a"], g, saved["e"], h)
    check(all(v.dtype == torch.bfloat16 for v in parts), "operand dtype")
    check(torch.equal(x, r) and torch.equal(r + write(parts[1], g), mid), "midpoint")
    check(torch.equal(join(parts), z), "full block replay")
    return z, parts


def diagnostic(left, right):
    def positions(a, b):
        mask = (a != b).any(-1)[0]
        return [int(mask[:U].sum()), int(mask[U]), int(mask[U + 1 :].sum())]

    return {
        k: positions(a, b)
        for k, a, b in zip(
            (*TAGS, "z"), (*left, join(left)), (*right, join(right)), strict=True
        )
    }
