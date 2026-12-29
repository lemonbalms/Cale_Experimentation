"""Hold the final MLP input change norm fixed while swapping the direction."""

import torch

from experiments.cale import axis_runtime as axis
from experiments.cale import causal_bypass_gpu as old
from experiments.cale import causal_normswap as p
from experiments.cale import region_runtime as rt
from experiments.cale.causal_stats import check


def match(x, y, z):
    origin = x.double()
    direction = y.double() - origin
    n = axis.length(direction)
    target = axis.length(z.double() - origin)
    check(((n > 0) & (target > 0)).all(), "zero scale")
    scale = target / n
    lo = torch.zeros_like(n)
    hi = scale * 2
    best = lo
    error = target
    for _ in range(17):
        mid = (lo + hi) * 0.5
        value = (origin + mid[:, None, None] * direction).to(x.dtype)
        length = axis.length(value.double() - origin)
        diff = (length - target).abs()
        best = torch.where(diff < error, mid, best)
        error = torch.minimum(diff, error)
        lo = torch.where(length < target, mid, lo)
        hi = torch.where(length < target, hi, mid)
    out = (origin + direction * best[:, None, None]).to(x.dtype)
    actual = out.double() - origin
    new = axis.length(actual)
    cosine = axis.dot(direction, actual) / (n * new)
    mismatch = (new / target - 1).abs()
    check(((mismatch <= 0.05) & (cosine >= 0.95)).all(), "direction or length")
    return out, {
        "scale": best.tolist(),
        "cosine": cosine.tolist(),
        "error": mismatch.tolist(),
    }


def split(z):
    return dict(zip(p.ARMS, z.chunk(len(p.ARMS)), strict=True))


def cross(mid, residual, update, log):
    n = mid.shape[0] // len(p.ARMS) * len(old.p.ARMS)
    old.cross(mid[:n], residual[:n], update[:n], log)
    d = split(mid)
    log["match"] = {}
    for key, src in p.ORIGIN.items():
        check(torch.equal(d[key], d[src]), "unclean receiver")
    for prefix, start in (("", "base"), ("r", "via")):
        for key, a, b in (("s_at_a", "skip", "attn"), ("a_at_s", "attn", "skip")):
            k = prefix + key
            q, log["match"][k] = match(
                *(d[tag][:, -1:] for tag in (start, prefix + a, prefix + b))
            )
            d[k][:, -1:] = q
            # Rotation only needs the final token. Keep earlier states untouched.
            tail = {tag: d[tag][:, -1:] for tag in (k, start)}
            rt.rotated(tail, log, k, start, slice(-1, None))
            for rot in p.ROT:
                d[k + "_" + rot][:, -1:] = tail[k + "_" + rot]


def reduce_rows(rows, perm, weights, block, weighted_sum):
    """Only tile the per-token reduction, leaving the grouped GEMMs intact."""
    size = len(p.ARMS) * block
    check(
        len(weights) == size and len(rows) == len(perm) == weights.numel(),
        "expert layout",
    )
    inverse = torch.empty_like(perm)
    inverse[perm] = torch.arange(len(perm), device=perm.device)
    inv = inverse.view_as(weights)
    outputs = []
    for i in range(0, size, block * 3):
        s = slice(i, i + block * 3)
        outputs.append(weighted_sum(rows[inv[s]], weights[s]))
    out = torch.cat(outputs)
    ids = torch.cat(
        [
            torch.arange(j * block, (j + 1) * block, device=perm.device)
            for j in (p.ARMS.index(k) for k in ("base", "via", "last", "cut"))
        ]
    )
    anchor = weighted_sum(rows[inv[ids]], weights[ids])
    check(torch.equal(anchor, out[ids]), "reduction overlap")
    return out


class SplitExperts(torch.nn.Module):
    """Same expert sort and GEMMs as lab_stream, smaller gather buffer."""

    def __init__(self, inner, block):
        super().__init__()
        self.inner = inner
        self.block = block
        self.verified = False

    def forward(self, x, index, weights):
        from transformers.integrations.moe import _grouped_linear, _weighted_sum

        check(
            self.mask is self.meter is self.inner.observe_routes is None,
            "masked expert call",
        )
        check(len(x) == len(index) and weights.shape == index.shape, "route layout")
        ordered, perm = index.flatten().sort()
        ends = torch.histc(ordered.int(), bins=256, min=0, max=255).cumsum(
            0, dtype=torch.int32
        )
        g, u = _grouped_linear(x[perm // index.shape[1]], self.inner.gu, ends).chunk(
            2, -1
        )
        z = torch.nn.functional.silu(g) * u
        del g, u
        rows = _grouped_linear(z, self.inner.down, ends)
        del z
        out = reduce_rows(rows, perm, weights, self.block, _weighted_sum)
        self.verified = True
        return out.to(x.dtype)


def final_forward(layer, run, h, log):
    inner = layer.mlp.experts
    split_experts = SplitExperts(inner, p.BATCH * h.shape[1])
    layer.mlp.experts = split_experts
    try:
        z = old.final_forward(layer, run, h, log, intervene=cross)
        check(split_experts.verified, "missing overlap")
        log["expert_overlap"] = ["base", "via", "last", "cut"]
        return z
    finally:
        layer.mlp.experts = inner


def program(i, z, log):
    if i < 38:
        return old.program(i, z, log)
    if i == 38:
        _, d, same = old.program(i, z, log)
        for k, start in p.ORIGIN.items():
            d[k] = d[start]
    else:
        d = split(z)
        n = z.shape[0] // len(p.ARMS) * len(old.p.ARMS)
        _, _, same = old.program(i, z[:n], log)
        check(set(log["match"]) == set(p.EXTRA), "missing crossed edit")
    for k, start in p.ORIGIN.items():
        check(torch.equal(d[k][:, :-1], d[start][:, :-1]), "prefix")
    return p.ARMS, d, same


if __name__ == "__main__":
    rt.run(p, program, final_forward=final_forward)
