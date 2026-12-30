"""Predict a scalar write from its source, then intervene on four normalizers."""

import torch
from torch.nn import functional as F

from experiments.cale import pivot_guava as p
from experiments.cale import pivot_mango_path as mango
from experiments.cale import pivot_mixer_gpu as mix
from experiments.cale import pivot_peach_path as prev
from experiments.cale import pivot_teak_edges as column
from experiments.cale.causal_stats import check


def moments(x, delta):
    x = x.double()
    delta = delta.double()
    return (
        x.square().mean(-1, True) + 1e-6,
        2 * (x * delta).mean(-1, True),
        delta.square().mean(-1, True),
    )


def gap(output, rows):
    y = F.linear(output.double(), rows.double())
    return y[..., 1] - y[..., 0]


def projected(r, source, inc, weights, rows):
    # Both endpoints are from one cache. The cache does not contain the new write.
    a, b = [mango.write(r, v.to(r["z"].dtype)) for v in (source, source + inc)]
    s, t = mix.parts(a, weights), mix.parts(b, weights)
    v = [
        mix.blend(*s, weights[0]),
        mix.cross(s, t, weights[0], 1),
        mix.cross(s, t, weights[0], 3),
        mix.blend(*t, weights[0]),
    ]
    base, frozen, direct, live = gap(torch.stack(v, 1), rows).unbind(1)
    return (
        torch.stack((frozen - base, direct - frozen, live - base), 1),
        t[1].double() - s[1].double(),
        (a, b),
    )


def predict(r, start, w, idx, values, weights, rows):
    # Only the switched product vector and upstream state are available.
    # Never pass the host projection, host output, or measured displacement.
    r = {**r, "mid": start}
    rounded = column.project(start, w)
    cache = F.linear(start.double(), w.double())
    inc = (values[:, 1].double() - values[:, 0].double())[:, None] * w[:, idx].double()
    a = mango.write(r, rounded)
    x = a.reshape(len(a), 1, 4, -1)
    delta = (inc * r["gate"].sigmoid().double())[:, None, None, :] * r[
        "mlp_gain"
    ].double()[:, None, :, None]
    q, c, e = moments(x, delta)
    y = x.double() + delta
    r1 = (q + c + e).rsqrt()
    check(
        torch.allclose(
            r1, (y.square().mean(-1, True) + 1e-6).rsqrt(), atol=1e-10, rtol=1e-11
        ),
        "predicted norm",
    )
    g = prev.gate(x, q.rsqrt().float(), weights)
    gate = prev.gate(y.to(x.dtype), r1.float(), weights)
    scale = 1 + weights[0].double().reshape(1, 1, 4, -1)

    def read(value, inv, mask):
        return gap(
            (value * inv * scale * mask.double().reshape_as(value)).mean(2).squeeze(1),
            rows,
        )

    source = read(x.double(), q.rsqrt(), g)
    fixed = read(y, q.rsqrt(), g)
    direct = read(y, r1, g)
    live = read(y, r1, gate)
    geo = torch.stack((fixed - source, direct - fixed, live - source), 1)
    low, lo, st_low = projected(r, rounded.double(), inc, weights, rows)
    high, hi, st_high = projected(r, cache, inc, weights, rows)
    check(st_low[0].equal(a), "source replay")
    return (
        a,
        torch.stack((geo, low, high), 1),
        [c, e, r1 - q.rsqrt(), lo, hi],
        (st_low, st_high),
    )


def grid(origin, state, weights, rows):
    x, r0, g = origin
    y, r1, _h = state
    q, c, e = moments(x, y.double() - x.double())
    check(
        (q + c > 0).all()
        and torch.allclose((q + c + e).rsqrt(), r1.double(), rtol=2e-6, atol=1e-9),
        "actual norm",
    )
    out = []
    bits = torch.tensor([1, 2, 4, 8], device=y.device).reshape(1, 1, 4, 1)
    for key in p.STATES:
        if isinstance(key, int):
            inv = torch.where(bits.bitwise_and(key) != 0, r1, r0)
            if key in (1, 2, 4, 8):
                # The complementary mask must return all four changed factors.
                check(
                    torch.where(bits == key, inv, r1).equal(r1)
                    and torch.where(bits == key, r0, inv).equal(r0),
                    "branch undo",
                )
            z = mix.blend(y, inv, g, weights[0])
        elif key in ("energy", "dot"):
            inv = (q + (c if key == "dot" else e)).rsqrt().float()
            inv = torch.where((c == 0) & (e == 0), r0, inv)
            z = mix.blend(y, inv, g, weights[0])
        else:
            z = mix.blend(*(state if key == "live" else origin), weights[0])
        out.append(z)
    check(
        out[0].equal(mix.cross(origin, state, weights[0], 1))
        and out[9].equal(mix.cross(origin, state, weights[0], 3)),
        "all four",
    )
    return out, gap(torch.stack(out, 1), rows), [q, c, e, r0.double(), r1.double()]


def branch(r, values, idx, mat, weights, rows, actual, rotate):
    start = r["mid"].clone()
    start[:, idx] = values[:, 0]
    upstream = {k: r[k] for k in ("gate", "z", "routed", "mlp_gain")}
    a, forecast, stats, replays = predict(
        upstream, start, mat, idx, values, weights, rows
    )
    # Score the real target only after constructing every prediction.
    left, b = prev.states(r, values, idx, mat)
    check(a.equal(left), "same source")
    origin = mix.parts(a, weights)
    out, y, observed = grid(origin, mix.parts(b, weights), weights, rows)
    check(out[13].equal(actual(a)) and out[12].equal(actual(b)), "live mixer")
    controls, gram = rotate(a, b)
    nulls = {}
    for s, u in controls.items():
        rot, z, _ = grid(origin, mix.parts(u, weights), weights, rows)
        check(rot[13].equal(out[13]) and rot[12].equal(actual(u)), "rotated mixer")
        nulls[s] = z.tolist()
    misses = torch.stack(
        [
            torch.count_nonzero(v != ref, dim=1)
            for ends in replays
            for v, ref in zip(ends, (a, b), strict=True)
        ],
        1,
    )
    summary = torch.cat(observed + stats, dim=-1).squeeze(1)
    check(all(torch.isfinite(v).all() for v in (forecast, y, summary)), "finite")
    return {
        "values": values.tolist(),
        "rows": y.tolist(),
        "gram": gram,
        "forecast": forecast.tolist(),
        "norms": summary.tolist(),
        "misses": misses.tolist(),
        **nulls,
    }, out


def trace(ref, switch, other, W, idx, weights, rows, actual, raw, pack, rotate):
    v = prev.scalars(ref, switch, idx)
    sources = {"own": (ref, v)}
    if other is not None:
        prior, sw = other
        sources["cross"] = (ref, prev.scalars(prior, sw, idx))
        # Both cue exchanges are evaluated in the last frame. 'return' uses
        # the first-cue recipient with the last-cue pair as its only change.
        sources["return"] = (prior, v)
    d = rows[1].double() - rows[0].double()
    matrices, geometry = column.edits(W, d / d.norm(), [idx], "axis")
    work = {"original": W, "raw": matrices["edit"]}
    scores, records = {}, {}
    cut = W.detach().clone()
    cut[:, idx] = 0
    for name, (r, values) in sources.items():
        za, zb = prev.states(r, values, idx, cut)
        check(za.equal(zb), "column blocked")
        for k, mat in work.items():
            item, z = branch(r, values, idx, mat, weights, rows, actual, rotate)
            records[k + "_" + name] = item
            if name == "own":
                for key, m in (("source", 13), ("frozen", 0), ("live", 12)):
                    scores[k + "_" + key] = pack(raw(z[m]))
            # Verify the intervention endpoints, then restore the donor
            # scalar and weight separately through the full vocabulary.
            start, end = prev.states(r, values, idx, mat)
            check(
                raw(actual(start)).equal(raw(z[13]))
                and raw(actual(end)).equal(raw(z[12])),
                "endpoint undo",
            )
        baseline = prev.states(r, values, idx, W)
        host = r["z"] + r["write"]
        if name == "own":
            check(baseline[1].equal(host), "host state")
            scores["host"] = pack(raw(actual(host)))
        restored = column.restore(W, work["raw"], [idx])
        replay = prev.states(r, values, idx, restored)
        check(
            all(a.equal(b) for a, b in zip(replay, baseline, strict=True)),
            "matrix undo",
        )
        original = r["mid"][:, idx]
        reset = prev.states(r, torch.stack((original, original), 1), idx, restored)[1]
        check(
            reset.equal(host) and raw(actual(reset)).equal(raw(actual(host))),
            "recipient undo",
        )
    check(column.restore(W, cut, [idx]).equal(W), "block undo")
    return {"records": records, "scores": scores, "controls": {}, "geometry": geometry}
