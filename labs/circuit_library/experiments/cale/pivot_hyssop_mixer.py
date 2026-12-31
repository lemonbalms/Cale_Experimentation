"""Cross final products and match control displacement at the realized head input."""

import torch

from experiments.cale import pivot_hyssop as p
from experiments.cale import pivot_lovage_mixer as mix
from experiments.cale.causal_stats import check


def subset(x, y, mask):
    h = x.clone()
    for i in range(4):
        if mask & (1 << i):
            h[:, :, i] = y[:, :, i]
    return h.mean(2).squeeze(1)


def matched(x, joint, other):
    # Neither token identities nor vocabulary weights enter this operation.
    u = x.double()
    delta = other.double() - u
    target = (joint.double() - u).norm(dim=1, keepdim=True)
    unit = delta / delta.norm(dim=1, keepdim=True).clamp_min(1e-30)
    direction = torch.stack((unit, -unit))
    low = torch.zeros_like(direction[..., :1])
    high = low + 4 * target

    def trial(f):
        candidate = (u + f * direction).to(x.dtype)
        return candidate, (candidate.double() - u).square().sum(
            -1, keepdim=True
        ) - target.square()

    for _ in range(22):
        mid = (low + high) / 2
        _, error = trial(mid)
        low, high = torch.where(error < 0, mid, low), torch.where(error < 0, high, mid)
    a, da = trial(low)
    b, db = trial(high)
    cand = torch.where(da.abs() <= db.abs(), a, b)
    norms = torch.cat((target, (cand.double() - u).norm(dim=-1).T), 1)
    check(torch.isfinite(norms).all(), "finite matching")
    return cand, norms.tolist()


def probe(lm, head, weights, u, v, index, mode, match):
    a, b = (mix.terms(mix.m.parts(h, weights), weights[0]) for h in (u, v))
    vectors = [subset(a, b, k) for k in range(16)]

    def read(x):
        return head(x[:, None]).squeeze(1)

    for k, h in ((0, u), (15, v)):
        truth = lm.hyper_connection_mixer(h[:, None]).squeeze(1)
        check(
            vectors[k].equal(truth) and read(vectors[k]).equal(read(truth)),
            "product reconstruction",
        )
    scores = {p.state(mode, k): mix.pack(read(z), index) for k, z in enumerate(vectors)}
    checks = {}
    if match:
        for op, base, put, control in [("Only", 0, 9, 6), ("Need", 15, 6, 9)]:
            r, norms = matched(vectors[base], vectors[put], vectors[control])
            checks[mode + op] = {
                "norms": norms,
                "scores": [mix.pack(read(c), index) for c in r],
            }
    return scores, checks


def reconstruct(parts, other, mask):
    carry, content, gain = [
        (x, y)[bool(mask & bit)]
        for x, y, bit in zip(parts, other, (1, 2, 4), strict=True)
    ]
    return carry + (content[:, None, :] * gain[:, :, None]).flatten(1)
