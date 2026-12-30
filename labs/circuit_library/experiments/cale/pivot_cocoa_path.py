"""Cross norm terms and stream subsets under fixed and fully updated gates."""

import torch

from experiments.cale import pivot_cocoa as p
from experiments.cale import pivot_cocoa_cache as cache
from experiments.cale import pivot_guava_path as old
from experiments.cale import pivot_mixer_gpu as mix
from experiments.cale import pivot_peach_path as prev
from experiments.cale import pivot_teak_edges as column
from experiments.cale.causal_stats import check


def predict(r, start, mat, idx, values, weights, rows):
    # Only the switched input and the two scalar endpoints can reach this function.
    inputs = {**r, "mid": start}
    change = (values[:, 1].double() - values[:, 0].double())[:, None]
    inc = change * mat[:, idx].double()
    trials = {}
    for k, source in cache.formats(start, mat):
        trials[k] = old.projected(inputs, source, inc, weights, rows)
    check(tuple(trials) == p.METHODS, "precision inventory")
    forecast, deltas, states = zip(*trials.values(), strict=True)
    return torch.stack(forecast, 1), torch.cat(deltas, -1).squeeze(1), states


def scales(origin, state):
    x, r0, _ = origin
    y, r1, _ = state
    q, c, e = old.moments(x, y.double() - x.double())
    check(
        (q + c > 0).all()
        and torch.allclose((q + c + e).rsqrt(), r1.double(), rtol=2e-6, atol=1e-9),
        "norm terms",
    )
    dot = (q + c).rsqrt().float()
    energy = (q + e).rsqrt().float()
    # A zero displacement must be an exact identity even at rounding boundaries.
    zero = e == 0
    dot = torch.where(zero, r0, dot)
    energy = torch.where(zero, r0, energy)
    bits = torch.tensor([1, 2, 4, 8], device=x.device).view(1, 1, 4, 1)
    inv = {}
    for key, (d, s) in p.GRID.items():
        use_d = bits.bitwise_and(d) != 0
        use_s = bits.bitwise_and(s) != 0
        inv[key] = torch.where(
            use_d, torch.where(use_s, r1, dot), torch.where(use_s, energy, r0)
        )
    for group, m in p.GROUPS.items():
        where = bits.bitwise_and(m) != 0
        for term, flip, partial, other in (
            ("solo", "rest", r1, r0),
            ("dot", "no_dot", dot, energy),
            ("energy", "no_energy", energy, dot),
        ):
            alone = inv[term + group]
            off = inv[flip + group]
            check(
                torch.where(where, partial, r0).equal(alone)
                and torch.where(where, other, r1).equal(off)
                and torch.where(where, r0, alone).equal(r0)
                and torch.where(where, r1, off).equal(r1),
                "stream complement",
            )
    return inv, torch.cat([q, c, e, r0.double(), r1.double()], -1).squeeze(1)


def grid(origin, state, weights, rows):
    inv, norms = scales(origin, state)
    y = state[0]
    out = {key: mix.blend(y, r, origin[2], weights[0]) for key, r in inv.items()}
    for group in ("3", "03"):
        r = inv["no_dot" + group]
        out["live_no_dot" + group] = mix.blend(
            y, r, prev.gate(y, r, weights), weights[0]
        )
    out["live"] = mix.blend(*state, weights[0])
    out["source"] = mix.blend(*origin, weights[0])
    check(
        tuple(out) == p.STATES
        and out["all"].equal(mix.cross(origin, state, weights[0], 3))
        and out["fixed"].equal(mix.cross(origin, state, weights[0], 1))
        and prev.gate(y, inv["all"], weights).equal(state[2]),
        "norm and gate undo",
    )
    return out, old.gap(torch.stack(list(out.values()), 1), rows), norms


def branch(r, values, idx, mat, weights, rows, actual, rotate):
    start = r["mid"].clone()
    start[:, idx] = values[:, 0]
    x = {k: r[k] for k in ("gate", "z", "routed", "mlp_gain")}
    forecast, pred, states = predict(x, start, mat, idx, values, weights, rows)
    a, b = prev.states(r, values, idx, mat)
    origin = mix.parts(a, weights)
    out, y, norms = grid(origin, mix.parts(b, weights), weights, rows)
    check(out["source"].equal(actual(a)) and out["live"].equal(actual(b)), "live mixer")
    controls, gram = rotate(a, b)
    nulls = {}
    for s, u in controls.items():
        rot, z, _ = grid(origin, mix.parts(u, weights), weights, rows)
        check(
            rot["source"].equal(out["source"]) and rot["live"].equal(actual(u)),
            "rotated endpoints",
        )
        nulls[s] = z.tolist()
    deltas = torch.stack(
        [u.double() - a.double() for u in (b, controls["plus"], controls["minus"])], 1
    )
    parts = deltas.unflatten(-1, (4, -1)).transpose(1, 2)
    grams = parts @ parts.transpose(-1, -2)
    misses = torch.stack(
        [
            torch.count_nonzero(u != t, dim=1)
            for pair in states
            for u, t in zip(pair, (a, b), strict=True)
        ],
        1,
    )
    check(all(torch.isfinite(v).all() for v in (forecast, pred, y, norms)), "finite")
    return {
        "values": values.tolist(),
        "rows": y.tolist(),
        "gram": gram,
        "streams": grams.tolist(),
        "forecast": forecast.tolist(),
        "norms": torch.cat([norms, pred], -1).tolist(),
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
                for key in p.BEHAVIOR:
                    scores[k + "_" + key] = pack(raw(z[key]))
            # Verify the intervention endpoints, then restore the donor
            # scalar and weight separately through the full vocabulary.
            start, end = prev.states(r, values, idx, mat)
            check(
                raw(actual(start)).equal(raw(z["source"]))
                and raw(actual(end)).equal(raw(z["live"])),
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
