"""Cross equal-length axis edits with every subset of the three downstream writes."""

from contextlib import ExitStack
from unittest.mock import patch

import torch

from experiments.cale import pivot_elm as p
from experiments.cale import pivot_flint_gpu as prev
from experiments.cale.causal_stats import check

g = prev.g
w = g.spine


def equal(x, u, ids):
    peer = g.s.peer(x)
    check(
        ((ids == 32) | (ids == 34)).all() and (g.s.peer(ids) != ids).all(), "AC pairs"
    )
    sense = (ids - 33).double()
    natural = (peer.double() - x.double()) @ u
    out = {p.NATIVE: x, p.FULL: peer}
    turns = {}
    projected = {}
    for key in p.LEVELS:
        step = natural if key == "core" else sense * int(key)
        end = (x.double() + step[:, None] * u).to(x.dtype)
        out[key] = end
        rot, turns[key] = g.s.rotate(x, end)
        out.update({key + "." + s: v for s, v in rot.items()})
        projected[key] = (((end.double() - x.double()) @ u) * sense).tolist()
    return out, {"turns": turns, "projected": projected}


def crossover(layer, lm, head, t):
    h = t["states"]["clean"].clone()
    grid = layer.mlp.experts
    layer.mlp.experts = w.prior.ReusePrefix(grid)
    ref = {}
    scores = {}
    held = t.pop("held")

    def apply(key, mask):
        h[:, -1] = (t["tails"] if mask & 1 else held)[key]
        with ExitStack() as stack:
            w.hooks(stack, layer, ref, mask, key == p.NATIVE)
            y = w.g.st.forward(layer, t["b"][0], h)
        if not mask:
            z = h[:, -1].to(y.device) + w.product(ref["attn"], ref["attn_gain"])
            check(
                y[:, -1].equal(z + w.product(ref["mlp"], ref["mlp_gain"])),
                "direct product replay",
            )
        return y, w.g.base.output(lm, head, y, t["b"][0])

    try:
        clean, ref_score = apply(p.NATIVE, 7)
        check(len(ref) == 4, "native products")
        for key in p.SOURCES:
            scores[key] = []
            for mask in range(8):
                y, s = apply(key, mask)
                check(y[:, :-1].equal(clean[:, :-1]), "prefix")
                scores[key].append(s)
    finally:
        layer.mlp.experts = grid
    w.late_native(layer, lm, head, t)
    live = t["out"]["scores"]
    check(
        tuple(live) == p.ARMS
        and ref_score == live[p.NATIVE]
        and all(v[-1] == live[k] for k, v in scores.items()),
        "reopened logits",
    )
    t["out"].update(paths={k: v[:-1] for k, v in scores.items()})


def read_bd(layer, lm, head, t, reader):
    states = g.iris.frozen(layer, lm, t)
    held = {k: lm.hyper_connection_mixer(x[:, None])[:, 0] for k, x in states.items()}
    native = []

    def capture(_, args):
        native.append(args[0][:, 0].clone())

    with head.register_forward_pre_hook(capture):
        w.late_native(layer, lm, head, t)
    check(
        len(native) == len(p.old.ARMS) + 2
        and native[0].equal(native[-1])
        and native[0].equal(held[p.NATIVE]),
        "native head",
    )
    out = t["out"]
    out["scores"].update(
        {k + ".7": g.iris.m.score(head, held[k]) for k in p.old.SOURCES}
    )
    data = {}
    for state, z, arm in zip(
        p.old.STATES,
        (native[0], native[1 + p.old.ARMS.index("core")], held["core"]),
        (p.NATIVE, "core", "core.7"),
        strict=True,
    ):
        data[state] = reader.run(head, z, out["scores"][arm], 0)
    out.update(reader=data, geometry=reader.stats, restored=reader.identity)


def run(dest, packed, source, folder, job):
    fit = prev.load_fit(p.ROOT)
    mu = prev.centers(p.ROOT, fit)
    vectors = g.iris.r.data()
    reader = None

    def operate(layer, slots):
        def build(x, ids, i):
            u = g.axis(
                torch.tensor(
                    vectors[p.PANELS[i // 8]], device=x.device, dtype=torch.float64
                )
            )
            return prev.residual(x, u) if i < 8 else equal(x, u, ids)

        for i, t in enumerate(slots):
            plan = p.old if i < 8 else p
            with patch.object(w.p, "SOURCES", plan.SOURCES):
                w.early(layer, t, i, plan, build)
            t["panel"] = i // 8

    def late(layer, lm, head, t):
        nonlocal reader
        if t["panel"]:
            crossover(layer, lm, head, t)
        else:
            if reader is None:
                reader = prev.Readout(head, folder / f"rows-{job}.safetensors", fit, mu)
            read_bd(layer, lm, head, t, reader)

    with (
        patch.object(g.iris.p, "SOURCES", p.old.SOURCES),
        patch.object(g.base.fold, "Fold", g.PrefixFold),
        patch.object(w.prior, "late", late),
    ):
        g.base.execute(p, dest, packed, source, job, "elm", 430, "lattice", operate)


if __name__ == "__main__":
    run(**vars(g.iris.g.cli.cli().parse_args()))
