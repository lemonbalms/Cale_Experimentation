"""Cross both inputs of the gate and direct RMS with the restored value fixed."""

import torch
from torch.nn import functional as F

from experiments.cale import pivot_kiwi_path as kiwi
from experiments.cale import pivot_mango_path as mango
from experiments.cale import pivot_mixer_gpu as mix
from experiments.cale import pivot_teak_edges as column
from experiments.cale.causal_stats import check


def gate(value, rms, weights):
    scale, down, up = weights
    h = mix.transform(value, rms, scale)
    return F.linear(F.silu(F.linear(h, down) / 4), up).sigmoid()


def combinations(before, after, weights):
    gates = {}
    for mask in (0, 2, 4, 6):
        value = after[0] if mask & 2 else before[0]
        rms = after[1] if mask & 4 else before[1]
        gates[mask] = gate(value, rms, weights)
    check(gates[0].equal(before[2]) and gates[6].equal(after[2]), "gate endpoints")
    for mask in range(8):
        yield after[0], after[1] if mask & 1 else before[1], gates[mask & 6]
    yield before


def ladder(before, after, weights, rows):
    # Keep the native final operations. Only use FP64 for the two vocabulary
    # rows. A separate ideal blend identifies rounding at the last reduction.
    mixed = []
    precise = []
    for v, r, g in combinations(before, after, weights):
        mixed.append(mix.blend(v, r, g, weights[0]))
        precise.append(mango.precise_mix(v.flatten(1), (v, r, g), weights[0]))

    def read(values):
        return F.linear(torch.stack(values, 1).double(), rows.double())

    check(
        mixed[0].equal(mix.cross(before, after, weights[0], 1))
        and mixed[1].equal(mix.cross(before, after, weights[0], 3))
        and mixed[6].equal(mix.cross(before, after, weights[0], 5))
        and mixed[7].equal(mix.cross(before, after, weights[0], 7)),
        "factor crossing",
    )
    return mixed, read(mixed), read(precise)


def states(r, values, idx, mat):
    endpoints = []
    for v in values.unbind(1):
        mid = r["mid"].clone()
        mid[:, idx] = v
        check(mid[:, idx].equal(v), "scalar source")
        endpoints.append(mango.write(r, column.project(mid, mat)))
    return endpoints


def branch(r, values, idx, mat, weights, rows, actual, rotate):
    a, b = states(r, values, idx, mat)
    origin = mix.parts(a, weights)
    final = mix.parts(b, weights)
    x, y, ideal = ladder(origin, final, weights, rows)
    check(actual(a).equal(x[8]) and actual(b).equal(x[7]), "live mixer")
    controls, gram = rotate(a, b)
    moves = {}
    for k, w in controls.items():
        h, z, _ = ladder(origin, mix.parts(w, weights), weights, rows)
        check(h[7].equal(actual(w)) and h[8].equal(x[8]), "control replay")
        moves[k] = z.tolist()
    d = rows[1].double() - rows[0].double()
    u = kiwi.transport(d, *kiwi.factors(origin, weights, r))
    change = values[:, 1].double() - values[:, 0].double()
    forecast = change * (u * mat[:, idx].double()).sum(1)
    check(
        torch.isfinite(y).all()
        and torch.isfinite(ideal).all()
        and torch.isfinite(forecast).all(),
        "finite",
    )
    # Exchange, then restore the gate inputs in reverse order.
    check(
        gate(final[0], final[1], weights).equal(final[2])
        and gate(origin[0], origin[1], weights).equal(origin[2]),
        "gate undo",
    )
    return {
        "values": values.tolist(),
        "rows": y.tolist(),
        "precise": ideal.tolist(),
        "prediction": forecast.tolist(),
        "gram": gram,
        **moves,
    }, x


def scalars(ref, switch, idx):
    return torch.stack((switch[:, idx], ref["mid"][:, idx]), dim=1)


def trace(
    ref, switch, other, donors, W, idx, weights, rows, actual, raw, pack, rotate, peer
):
    v = scalars(ref, switch, idx)
    sources = {"own": (ref, v), "opposite": (ref, peer(v)), "foreign": (ref, v[donors])}
    if other is not None:
        prior, sw = other
        sources["cross"] = (ref, scalars(prior, sw, idx))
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
        za, zb = states(r, values, idx, cut)
        check(za.equal(zb), "column blocked")
        baseline = states(r, values, idx, W)
        host = r["z"] + r["write"]
        if name == "own":
            check(baseline[1].equal(host), "host state")
            scores["host"] = pack(raw(actual(host)))
        for k, mat in work.items():
            item, z = branch(r, values, idx, mat, weights, rows, actual, rotate)
            records[k + "_" + name] = item
            if name == "own":
                for key, m in (("source", 8), ("frozen", 0), ("live", 7)):
                    scores[k + "_" + key] = pack(raw(z[m]))
            # Verify the intervention endpoints, then restore the donor
            # scalar and weight separately through the full vocabulary.
            start, end = states(r, values, idx, mat)
            check(
                raw(actual(start)).equal(raw(z[8]))
                and raw(actual(end)).equal(raw(z[7])),
                "endpoint undo",
            )
        restored = column.restore(W, work["raw"], [idx])
        replay = states(r, values, idx, restored)
        check(
            all(a.equal(b) for a, b in zip(replay, baseline, strict=True)),
            "matrix undo",
        )
        original = r["mid"][:, idx]
        reset = states(r, torch.stack((original, original), 1), idx, restored)[1]
        check(
            reset.equal(host) and raw(actual(reset)).equal(raw(actual(host))),
            "recipient undo",
        )
    check(column.restore(W, cut, [idx]).equal(W), "block undo")
    return {"records": records, "scores": scores, "controls": {}, "geometry": geometry}
