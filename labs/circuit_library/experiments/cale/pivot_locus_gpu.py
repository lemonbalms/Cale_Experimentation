"""Cross-context writes with no sample selection or per-sample donor states."""

import torch

from experiments.cale import pivot_axis_gpu as a
from experiments.cale import pivot_locus as p
from experiments.cale.causal_stats import check

I = p.I
norm = a.edge.length


def audit(base, fixed, goal, axis, direction):
    delta = fixed.float() - base.float()
    n = norm(goal)
    b = norm(base.float())
    size = norm(delta)
    leak = a.dot(delta, axis).abs()
    cos = a.dot(delta, direction) / (size * norm(direction)).clamp_min(1e-20)
    valid = torch.where(
        n < 0.002 * b,
        (abs(n - size) <= 0.002 * b) & (leak <= 0.002 * b),
        (abs(n - size) <= 0.03 * n) & (leak < 0.03 * size),
    )
    return valid, torch.stack((n, size, leak, b, cos), -1)


def matched(base, direction, goal, d):
    fixed, _ = a.edge.match(base, direction, goal)
    ok, before = audit(base, fixed, goal, d, direction)
    after = before
    for c in (0.12, 0.06, 0.03):
        if ok.all():
            break
        mask = base.float().abs() <= c * norm(goal)[..., None]
        u = direction * mask
        r = d * mask
        adjusted = u - r * (a.dot(u, r) / a.dot(r, r).clamp_min(1e-20))[..., None]
        candidate, _ = a.edge.match(base, adjusted, goal)
        good, stats = audit(base, candidate, goal, d, direction)
        take = (~ok & good)[..., None]
        fixed = torch.where(take, candidate, fixed)
        after = torch.where(take, stats, after)
        ok = ok | good
    return fixed, before, after


def intervene(kernel, kernels, start, y, run, *, basis, group, layer):
    d, other, means = (b[group] for b in basis)
    raw = a.pack(run(kernel, y))
    no = a.pack(run(kernels["lag1"], y))
    dest = (slice(None), slice(None), slice(None), slice(start, None), -2)
    x = raw[dest]
    pos = a.dot(x.float() - no[dest].float(), d)
    shift = means.flip(0)[:, None] - pos
    out = raw.clone()
    v = out[dest]
    edit, pairs = p.conditions(layer)
    ix = [I[k] for k in edit + ["self"]]
    shift[I["self"]] = means[:, None] - pos[I["self"]]
    v[ix] = (x[ix].float() + d * shift[ix][..., None]).to(x.dtype)
    delta = v[ix].float() - x[ix].float()
    primary = torch.stack(
        (
            norm(delta),
            norm(x[ix].float()),
            a.dot(delta, d) * shift[ix].sign(),
            shift[ix].abs(),
        ),
        -1,
    )
    ctrl = [I[k + "." + tag] for k, _ in pairs for tag in p.CONTROL]
    targets = [I[t] for _, t in pairs for _ in p.CONTROL]
    goal = v[targets].float() - x[targets].float()
    axes = torch.stack([a.edge.rotate(d), other]).repeat(3, 1)
    direction = (
        axes[:, None, None, :] * torch.where(a.dot(goal, d) < 0, -1.0, 1.0)[..., None]
    )
    v[ctrl], before, after = matched(x[ctrl], direction, goal, d)
    j = I["undo"]
    v[j] = x[j].float() + d * shift[j][..., None]
    # Only the clean stream shares undo's incoming state at later layers.
    expect = (x[0].float() + d * shift[0][..., None]).to(x.dtype)
    check(v[j].equal(expect) and not v[j].equal(x[j]), "undo did not apply")
    if layer == p.LAYERS[0]:
        check(v[j].equal(v[I["all"]]), "first dose")
    v[j] = a.pack(run(kernels["restore"], y))[dest][j]
    check(out[j].equal(raw[0]), "restore")
    check(
        out[0].equal(raw[0])
        and out[..., :start, :].equal(raw[..., :start, :])
        and out[..., :-2].equal(raw[..., :-2])
        and out[..., -1].equal(raw[..., -1]),
        "off-site edit",
    )
    return out.flatten(0, 2), primary, before, after


if __name__ == "__main__":
    a.run(**vars(a.base.cli().parse_args()), study=p, key="locus", edit=intervene)
