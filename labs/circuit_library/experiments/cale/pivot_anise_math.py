"""Dual-coordinate interventions and score-blind matching at native precision."""

import torch

from experiments.cale import pivot_anise as p
from experiments.cale.causal_stats import check


def axes(weights):
    # Four rows in the order ga, ua, gb, ub. Use the unique symmetric whitening map.
    w = weights.double()
    s = w @ w.T
    e, v = torch.linalg.eigh(s.cpu())
    check(e[0].item() > 1e-9 * e[-1].item(), "independent rows")
    q = ((v * e.rsqrt()) @ v.T).to(w.device) @ w
    dual = torch.linalg.solve(s.cpu(), w.cpu()).to(w.device)
    eye = torch.eye(4, device=w.device, dtype=torch.float64)
    check(
        torch.allclose(dual @ w.T, eye, atol=1e-10, rtol=0)
        and torch.allclose(q @ q.T, eye, atol=1e-10, rtol=0),
        "right inverse and isometry",
    )
    return w, dual, q


def project(bases, delta, donor):
    w, dual, q = bases[0]
    coords = delta.double() @ w.T
    signs = torch.tensor(
        [[int(i in ids) for i in range(4)] for ids in p.PARTS.values()],
        dtype=w.dtype,
        device=w.device,
    )
    target = coords[None] * signs[:, None]
    target[-1] = donor.double() @ w.T
    selected = target @ dual
    check(
        torch.allclose(selected @ w.T, target, atol=1e-10, rtol=0)
        and torch.allclose(selected[4] + selected[5], selected[6], atol=1e-10, rtol=0),
        "selected coordinates",
    )
    a, b = selected.chunk(2, dim=-1)
    rot = torch.cat((b, -a), dim=-1)
    coeff = selected @ q.T
    motions = torch.stack(
        [selected, rot, -rot, coeff @ bases[1][2], coeff @ bases[2][2]]
    )
    sizes = motions.square().sum(-1)
    check(
        torch.allclose(sizes, sizes[:1], atol=1e-10, rtol=1e-10)
        and ((selected * rot).sum(-1).abs() < 1e-10).all(),
        "planned dose",
    )
    return motions, target


def match(origin, motions, dtype):
    # Match the rounded displacement, not the planned floating-point amplitude.
    treated = (origin + motions[0]).to(dtype)
    goal = (treated.double() - origin).square().sum(-1, keepdim=True)
    direction = motions[1:]
    low = torch.zeros_like(direction[..., :1])
    high = low + 4
    for _ in range(16):
        scale = (low + high) * 0.5
        shift = (origin + scale * direction).to(dtype).double() - origin
        small = shift.square().sum(-1, keepdim=True) < goal
        low, high = torch.where(small, scale, low), torch.where(small, high, scale)

    def trial(scale):
        x = (origin + scale * direction).to(dtype)
        return x, abs((x.double() - origin).square().sum(-1, keepdim=True) - goal)

    a, da = trial(low)
    b, db = trial(high)
    return torch.cat((treated[None], torch.where(da <= db, a, b)))


def gram(delta, w, target):
    realized = delta[0] @ w.T
    error = (realized - target).square().sum(-1)
    energy = target.square().sum(-1)
    x = delta.permute(1, 2, 0, 3)
    g = x @ x.transpose(-1, -2)
    return [
        {
            "gram": g[:, z::2].sum(1).tolist(),
            "rounding": torch.stack(
                [energy[:, z::2].sum(1), error[:, z::2].sum(1)], 1
            ).tolist(),
        }
        for z in (0, 1)
    ]
