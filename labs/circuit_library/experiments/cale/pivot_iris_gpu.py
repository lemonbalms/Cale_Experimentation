"""Hold later injections constant, replay the readout and expose the final inputs."""

import json
from contextlib import ExitStack
from unittest.mock import patch

from experiments.cale import (
    full,
    preflight,
)
from experiments.cale import pivot_iris as p
from experiments.cale import pivot_mixer_gpu as m
from experiments.cale import pivot_ribbon_gpu as r
from experiments.cale import pivot_spine_gpu as w
from experiments.cale.causal_stats import check

s, g = r.s, w.g


def frozen(layer, lm, t):
    b = t["b"][0]
    h = t["states"]["clean"].clone()
    grid = layer.mlp.experts
    layer.mlp.experts = w.prior.ReusePrefix(grid)
    ref = {}
    held = t.pop("held")
    states = {}
    try:
        for k in (p.NATIVE, *p.SOURCES):
            if k != p.NATIVE:
                h[:, -1] = held[k]
            with ExitStack() as stack:
                w.hooks(stack, layer, ref, 0, k == p.NATIVE)
                y = g.st.forward(layer, b, h)
            if k == p.NATIVE:
                native = y
                check(len(ref) == 4, "native writes")
            expected = h[:, -1].to(y.device) + w.product(ref["attn"], ref["attn_gain"])
            expected = expected + w.product(ref["mlp"], ref["mlp_gain"])
            check(
                y[:, -1].equal(expected) and y[:, :-1].equal(native[:, :-1]),
                "direct bypass",
            )
            states[k] = y[:, -1].clone()
    finally:
        layer.mlp.experts = grid
    return states


def corners(mixer, states, weights):
    pieces = {k: m.parts(x, weights) for k, x in states.items()}
    z = {}
    for k in p.SOURCES:
        for mask in range(8):
            x = m.cross(pieces[p.NATIVE], pieces[k], weights[0], mask)
            key = p.arm(k, mask)
            if mask in (0, 7):
                endpoint = states[p.NATIVE if mask == 0 else k]
                check(mixer(endpoint[:, None])[:, 0].equal(x), "mixer identity")
            z[key] = x
    check(tuple(z) == p.ARMS, "all corners")
    return z


def save(dest, job, records, plan, number, name):
    out = dest.parent / f"pivot-{number}" / f"{name}-{job}.json"
    main = preflight.read(dest / f"ribbon-{job}.json")
    check(
        len(records) == 24 and main["spec"] == p.prev.spec() and not out.exists(),
        "shared coverage",
    )
    main.update(spec=plan.spec(), rows=records)
    full.atomic(out, json.dumps(main, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", number, job, flush=True)


def guard(dest, job, plan, number, name):
    out = dest.parent / f"pivot-{number}" / f"{name}-{job}.json"
    check(
        not out.exists()
        and out.parent.is_dir()
        and preflight.read(plan.ROOT / f"pivot-{name}-inputs.json") == plan.spec(),
        "destination",
    )


def run(dest, packed, source, folder, job, measure=None):
    guard(dest, job, p, 419, "iris")
    records = []
    weights = None

    def late(layer, lm, head, t):
        nonlocal weights
        if weights is None:
            weights = m.parameters(lm.hyper_connection_mixer)[0]
        states = frozen(layer, lm, t)
        z = corners(lm.hyper_connection_mixer, states, weights)
        scores = {k: m.score(head, x) for k, x in z.items()}
        actual = {}

        def capture(_, args):
            actual["x"] = args[0][:, 0].clone()

        with head.register_forward_pre_hook(capture):
            w.late_native(layer, lm, head, t)
        check(
            actual["x"].equal(z[p.NATIVE])
            and t["out"]["scores"][p.NATIVE] == scores[p.NATIVE],
            "native restored",
        )
        records.append({"turns": {}, "scores": scores})
        if measure is not None:
            measure(head, z, scores)

    with (
        patch.object(w.p, "SOURCES", p.SOURCES),
        patch.object(s, "early", w.early),
        patch.object(w.prior, "late", late),
    ):
        r.run(dest, packed, source, folder, job)
    save(dest, job, records, p, 419, "iris")


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
