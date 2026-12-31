"""In-process edits to one real projection bank with paired orthogonal redirects."""

import torch

from experiments.cale import pivot_tulsi as p
from experiments.cale.causal_stats import check


def basis(v):
    # Four independent gain coefficients multiply the same 2048-wide write.
    rows = v.detach().double().cpu().reshape(4, -1).T
    extended = torch.cat((rows, rows.roll(1, 0)), 1)
    q, r = torch.linalg.qr(extended, mode="reduced")
    check(
        q.shape == (len(rows), 8) and r.diag().abs().min() > 1e-9,
        "independent output directions",
    )
    return q[:, :4].contiguous(), q[:, 4:].contiguous()


def alter(original, weight, pair, cut):
    """Measure the rounded edit's norm, relative leakage and cosine to real deletion."""
    q, other = pair
    target = {"remove": -q, "plus": other, "minus": -other}[cut]
    source = original.reshape(-1, *original.shape[-2:])
    dest = weight.view_as(source)
    totals = torch.zeros(5, dtype=torch.float64, device=q.device)
    for x, y in zip(source.split(8), dest.split(8), strict=True):
        w = x.double()
        coords = q.T @ w
        erase = (w - q @ coords).to(weight.dtype).double() - w
        y.copy_(w + target @ coords)
        delta = y.double() - w
        remain = q.T @ y.double()
        totals += torch.stack(
            [
                delta.square().sum(),
                coords.square().sum(),
                remain.square().sum(),
                (delta * erase).sum(),
                erase.square().sum(),
            ]
        )
    a, b, c, d, e = totals.tolist()
    check(min(a, b, e) > 0, "nontrivial perturbation")
    return [a**0.5, (c / b) ** 0.5, d / (a * e) ** 0.5]


def valid(stats):
    length, after, cos = stats["remove"]
    return (
        length > 0
        and after <= 0.1
        and cos > 0.95
        and all(
            0.95 <= size / length <= 1.05
            and abs(dot) <= 0.05
            and 0.95 <= remaining <= 1.05
            for size, remaining, dot in (stats["plus"], stats["minus"])
        )
    )


def experiment(weight, direction, read):
    check(
        weight.is_contiguous() and weight.dtype == torch.bfloat16, "native weight bank"
    )
    pair = tuple(t.to(weight.device) for t in basis(direction))
    original = weight.clone()
    stats = {}
    try:
        read("before")
        for cut in p.CUTS:
            stats[cut] = alter(original, weight, pair, cut)
            read(cut)
    finally:
        weight.copy_(original)
    check(weight.equal(original), "projection restoration")
    read("after")
    return stats
