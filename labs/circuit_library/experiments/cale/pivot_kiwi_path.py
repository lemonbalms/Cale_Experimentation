"""Transport a fixed mixer back to the shared projection and replay physical edits."""

import torch
from torch.nn import functional as F

from experiments.cale import pivot_kiwi as p
from experiments.cale import pivot_mixer_gpu as mix
from experiments.cale import pivot_teak_edges as column
from experiments.cale.causal_stats import check


def donors(ids):
    # Rows occur in pairs with randomized order. Align on ending, never on score.
    j = (torch.arange(len(ids), device=ids.device) + 2) % len(ids)
    j = torch.where(ids[j] == ids, j, j ^ 1)
    check(ids[j].equal(ids) and len(j.unique()) == len(j) and len(j) >= 4, "peer map")
    return j


def factors(parts, weights, r):
    n = len(r["z"])
    N = 1 + weights[0].double().reshape(1, 4, -1)
    R = (r["mlp_gain"].double() * parts[1].double().view(n, 4)).unsqueeze(-1)
    G = parts[2].double().view(n, 4, -1)
    S = r["gate"].sigmoid().double().view(n, 1)
    return N, R, G, S


def transport(d, N, R, G, S):
    return d * S * (N * R * G).mean(1)


def forecast(d, fac, step, w):
    N, R, G, S = fac
    # All eight scalar forecasts have a common step and column within an arm.
    values = []
    for k in range(8):
        u = transport(
            d,
            N if k & 1 else torch.ones_like(N),
            R if k & 2 else R.mean(1, keepdim=True),
            G if k & 4 else G.mean((1, 2), keepdim=True),
            S,
        )
        values.append((u * w).sum(1) * step)
    # Compare a forward write with the reverse product, before BF16 rounding.
    dz = (step[:, None] * w * S)[:, None, :] * R
    out = ((dz * N * G).mean(1) * d).sum(1)
    check(torch.allclose(values[-1], out, atol=1e-10, rtol=1e-11), "transport identity")
    return torch.stack(values + [out], dim=1).tolist()


def axes(d, fac, other):
    N, R, G, S = fac
    full = transport(d, N, R, G, S)
    inputs = (d, d * N.mean(1), d * G.mean(1), full, full[other])
    return {
        k: F.normalize(z.expand_as(full), dim=-1)
        for k, z in zip(p.EDITS, inputs, strict=True)
    }


def edits(w, u):
    check((abs(u.norm(dim=1) - 1) < 1e-9).all(), "unit direction")
    a = w.double()
    size = (a * u).sum(1)
    shift = size[:, None] * u
    pair = shift.unflatten(-1, (-1, 2))
    turn = torch.stack((pair[..., 1], -pair[..., 0]), -1).flatten(-2)
    rows = (a + torch.stack((-shift, turn, -turn), dim=1)).to(w.dtype)
    x = rows.double() - a
    after = (rows[:, 0].double() * u).sum(1)
    return rows, {
        "gram": (x @ x.transpose(1, 2)).tolist(),
        "ideal": size.tolist(),
        "remaining": after.tolist(),
    }


def project_pair(inputs, work, idx, cols):
    # Retain the model's 4096-row BF16 GEMM at every edit. Each prompt's
    # two endpoints use the very same weights, even with row-specific axes.
    if cols is None or cols[:1].expand_as(cols).equal(cols):
        if cols is not None:
            work[:, idx] = cols[0]
        return F.linear(inputs, work)[:128].clone()
    values = []
    for j in range(64):
        work[:, idx] = cols[j]
        z = F.linear(inputs, work)
        values.append(torch.stack((z[j], z[64 + j])))
    return torch.stack(values, dim=1).flatten(0, 1)


def trace(switch, W, d, idx, r, weights, other, actual, score, rotate, write, logits):
    host = r["mid"]
    x = host.clone()
    x[:, idx] = switch
    step = host[:, idx].double() - switch.double()
    inputs = torch.cat((x, host)).repeat(32, 1)
    original = W[:, idx]
    work = W.detach().clone()

    def state(s):
        return r["z"] + write(r["routed"], s, r["gate"], r["mlp_gain"])

    def endpoints(cols=None):
        return tuple(state(z) for z in project_pair(inputs, work, idx, cols).chunk(2))

    src, end = endpoints()
    check(
        src.equal(state(column.project(x, W))) and end.equal(r["z"] + r["write"]),
        "grid",
    )
    back = host.clone()
    back[:, idx] = (host[:, idx].double() - step).to(host.dtype)
    check(
        back.equal(x) and logits(src).equal(logits(state(column.project(back, W)))),
        "scalar undo",
    )
    a, b = endpoints(torch.zeros_like(original).expand(64, -1))
    check(a.equal(b), "zero column")
    directions = axes(d, factors(mix.parts(src, weights), weights, r), other)
    controls, weights_check, predictions = {}, {}, {}
    scores = {"host": score(actual(end))}

    def run(name, start, finish, w, control):
        before = mix.parts(start, weights)
        origin = mix.blend(*before, weights[0])
        check(origin.equal(actual(start)), "source mixer")
        scores[name + "_source"] = score(origin)
        if control:
            predictions[name] = forecast(
                d, factors(before, weights, r), step, w.double()
            )
            moves, gram = rotate(start, finish)
            turns = {k: mix.parts(h, weights) for k, h in moves.items()}
        target = mix.parts(finish, weights)
        for stage, mask in zip(p.STAGES[:2], (1, 7), strict=True):
            h = mix.cross(before, target, weights[0], mask)
            if mask == 7:
                check(h.equal(actual(finish)), "live mixer")
            label = name + "_" + stage
            scores[label] = score(h)
            if control:
                controls[label] = {
                    "gram": gram,
                    **{
                        k: score(mix.cross(before, v, weights[0], mask))
                        for k, v in turns.items()
                    },
                }

    def undo():
        work[:, idx] = original
        x0, x1 = endpoints()
        check(work.equal(W) and x0.equal(src) and x1.equal(end), "weight restoration")
        return x0, x1

    undo()
    run("original", src, end, original, True)
    for arm, u in directions.items():
        cols, stats = edits(original, u)
        stats["alignment"] = (u * directions["local"]).sum(1).tolist()
        weights_check[arm] = stats
        for j, k in enumerate(("", *p.NULLS)):
            v = cols[:, j]
            run(arm + ("_" + k if k else ""), *endpoints(v), v, not k)
            undo()
    for x0, y0 in zip(endpoints(), (src, end), strict=True):
        check(logits(x0).equal(logits(y0)), "logit undo")
    return {
        "scores": scores,
        "controls": controls,
        "weights": weights_check,
        "predictions": predictions,
        "step": step.tolist(),
    }
