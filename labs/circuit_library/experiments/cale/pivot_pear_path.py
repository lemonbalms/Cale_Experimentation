"""Bound the scalar displacement, then switch final RMS and sigmoid separately."""

import torch

from experiments.cale import pivot_mixer_gpu as mix
from experiments.cale import pivot_pear as p
from experiments.cale import pivot_teak_edges as column
from experiments.cale.causal_stats import check


def variants(grid, effects, idx, term):
    host = grid[:, 0, idx, 2]
    switch = grid[:, -1, idx, 2]
    values = {"host": host, "switch": switch}
    lo, hi = torch.minimum(host, switch), torch.maximum(host, switch)
    for n, k in enumerate(p.QUARTERS, 1):
        z = switch.double() + (host.double() - switch.double()) * (n / 4)
        values[k] = z.to(host.dtype)
    for mode, label, base in (("native", "nt", host), ("switch", "sw", switch)):
        removed = (base.double() - effects[mode][term][:, idx]).to(host.dtype)
        values[label + "_drop"] = removed
        values[label + "_clip"] = removed.clamp(lo, hi)
        values[label + "_reverse"] = (2 * base.double() - removed.double()).to(
            host.dtype
        )
    check(
        values["restore"].equal(host)
        and torch.isfinite(torch.stack(list(values.values()))).all(),
        "finite endpoints",
    )
    return values


def project(mid, matrix, idx, value):
    z = mid.clone()
    z[:, idx] = value
    return column.project(z, matrix)


def replay(state, weights, source=None):
    target = mix.parts(state, weights)
    if source is None:
        return target, {"live": mix.blend(*target, weights[0])}
    return target, {
        k: mix.cross(source, target, weights[0], mask)
        for k, mask in zip(p.ARCS, (1, 3, 7), strict=True)
    }


def trace(values, W, reader, idx, ref, weights, actual, score, rotate, write, logits):
    # Each weight edit has its own starting state. Keep global rival IDs fixed.
    matrices, geometry = column.edits(W, reader, [idx], "axis")
    cut = W.detach().clone()
    cut[:, idx] = 0
    scores, controls = {}, {}

    def state(z, mat):
        return ref["z"] + write(
            ref["routed"],
            project(ref["mid"], mat, idx, z),
            ref["gate"],
            ref["mlp_gain"],
        )

    zero = state(values["host"], cut)
    clean = {}
    for branch, mat in {"original": W, **matrices}.items():
        targets = p.MOVES if branch == "original" else p.FOCUS
        endpoints = {k: state(values[k], mat) for k in ("host", "switch")}
        snapshots = {}
        for k, v in endpoints.items():
            pieces, z = replay(v, weights)
            snapshots[k] = pieces
            check(actual(v).equal(z["live"]), "source mixer")
            scores[p.arm(branch, k, "live")] = score(z["live"])
        for k in targets:
            start = p.start(k)
            src = endpoints[start]
            end = state(values[k], mat)
            before = snapshots[start]
            _, points = replay(end, weights, before)
            check(points["live"].equal(actual(end)), "dynamic mixer")
            if k == "restore":
                check(end.equal(endpoints["host"]), "exact restoration")
            if branch == "original":
                clean[k] = end
                check(state(values[k], cut).equal(zero), "full cut")
                undo = (
                    values[k].double() + (values[start].double() - values[k].double())
                ).to(values[k].dtype)
                check(
                    undo.equal(values[start])
                    and state(undo, W).equal(src)
                    and logits(state(undo, W)).equal(logits(src)),
                    "product undo",
                )
            stages = p.ARCS if k in p.FOCUS else ("live",)
            for stage in stages:
                scores[p.arm(branch, k, stage)] = score(points[stage])
            if branch not in p.NULLS:
                turned, gram = rotate(src, end)
                null = {s: replay(h, weights, before)[1] for s, h in turned.items()}
                for stage in stages:
                    controls[p.arm(branch, k, stage)] = {
                        "gram": gram,
                        **{s: score(null[s][stage]) for s in p.NULLS},
                    }
        if branch == "original":
            clean.update(endpoints)
        else:
            restored = column.restore(W, mat, [idx])
            for k in ("host", "switch", *p.FOCUS):
                check(state(values[k], restored).equal(clean[k]), "weight restoration")
    restored = column.restore(W, cut, [idx])
    for k, expected in clean.items():
        z = state(values[k], restored)
        check(
            z.equal(expected)
            and logits(z).equal(logits(expected))
            and score(actual(z)) == scores[k],
            "endpoint undo",
        )
    return {
        "scores": scores,
        "controls": controls,
        "weights": geometry,
        "scalar": {k: v.tolist() for k, v in values.items()},
    }
