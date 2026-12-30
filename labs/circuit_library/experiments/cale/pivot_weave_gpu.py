"""Cross the residual, other heads, injection gains and prefix under fixed norm signals."""

from unittest.mock import patch

import torch

from experiments.cale import pivot_deposit_gpu as source
from experiments.cale import pivot_weave as p
from experiments.cale.causal_stats import check

g, base, arrow = source.g, source.base, source.arrow
peer = arrow.peer
late_native = base.cube.prior.late


def signals(core, z, norm):
    out = {
        "x": norm(core, z),
        "y": norm(peer(core), peer(z)),
        "z": norm(peer(core), z),
        "w": norm(core, peer(z)),
    }
    check(all(peer(out[k]).equal(out[p.FLIP[k]]) for k in p.CORNERS), "shared corners")
    return out


def gather(t, layer):
    saved = []

    def record(_, args, out):
        check(args[0].equal(out[1]), "residual input")
        saved.append(tuple(v[:, -1].clone() for v in out[1:]))

    with layer.attn_hyper_connection.register_forward_hook(record):
        c, _ = source.collect(layer, t)
    h = signals(c["core"], c["gate"], layer.linear_attn.norm)
    check(h["x"].equal(t["heads"][:, 5]) and len(saved) == 1, "corners")
    res, gain = saved[0]
    check(
        res.shape == (64, 8192)
        and gain.shape == (64, 4)
        and gain.equal(2 * (t["z"] / 4).sigmoid()),
        "context shape",
    )
    others = torch.cat((t["heads"][:, :5], t["heads"][:, 6:]), dim=1)
    return h, (others, res, gain)


def contexts(inputs):
    flips = tuple(map(peer, inputs))
    mixes = {
        str(i): tuple(flips[j] if i & (1 << j) else x for j, x in enumerate(inputs))
        for i in range(8)
    }
    geometries = {}
    for i, (name, x, y) in enumerate(zip(p.CONTROLS, inputs, flips, strict=True)):
        turns = arrow.lattice.rotate(x, y)
        geometries[name] = arrow.gram(
            arrow.metrics(
                *(v.flatten(1) for v in (x, y, turns["plus"], turns["minus"]))
            )
        ).tolist()
        for sense, v in turns.items():
            mixes[name + "_" + sense] = (*inputs[:i], v, *inputs[i + 1 :])
    return mixes, geometries


def join(others, h):
    return torch.cat((others[:, :5], h[:, None], others[:, 5:]), dim=1)


def early(layer, t):
    h, inputs = gather(t, layer)
    mixes, turns = contexts(inputs)
    grid = layer.mlp.experts
    layer.mlp.experts = base.cube.prior.ReusePrefix(grid)
    tails = {}

    def run(ctx, signal):
        others, res, gain = ctx
        seen = []

        def residual(_, args, out):
            check(
                out[1][:, -1].equal(inputs[1]) and out[2][:, -1].equal(inputs[2]),
                "original background",
            )
            r, w = out[1].clone(), out[2].clone()
            r[:, -1] = res
            w[:, -1] = gain
            seen.append("add")
            return out[0], r, w

        def project(_, args):
            y = args[0].clone().reshape(64, 64, 32, 128)
            check(y[:, -1].equal(t["heads"]), "head input")
            y[:, -1] = join(others, signal)
            seen.append("project")
            return (y.reshape_as(args[0]),)

        with (
            layer.attn_hyper_connection.register_forward_hook(residual),
            layer.linear_attn.out_proj.register_forward_pre_hook(project),
        ):
            y = g.st.forward(layer, t["b"][0], t["states"]["clean"])
        check(seen == ["add", "project"], "route")
        return y

    try:
        native = None
        for key in p.MIX:
            for corner, signal in h.items():
                y = run(mixes[key], signal)
                if native is None:
                    native = y
                    check(y.roll(17, 0).cpu().equal(t["roll"]), "permuted 38")
                check(y[:, :-1].equal(native[:, :-1]), "38 prefix")
                tail = y[:, -1].cpu()
                if key.isdigit() and int(key) >= 4:
                    other = p.label(7 ^ int(key), p.FLIP[corner])
                    check(tail.equal(peer(tails[other])), "complementary 38 tails")
                tails[p.label(key, corner)] = tail
        restored = run(tuple(map(peer, mixes["7"])), peer(h["y"]))
        check(restored.equal(native), "38 restored")
        tails["undo.undo"] = restored[:, -1].cpu()
        t.update(record={"turns": turns}, tails=tails, states={"clean": native.cpu()})
    finally:
        layer.mlp.experts = grid


def exact_gap(x, weights, ids):
    rows = weights[ids].double()
    return (x.double() * (rows - peer(rows))).sum(-1)


def late(layer, lm, head, t):
    b = t["b"][0]
    ids = b["x"][:, 55]
    check(
        ids.shape == (64,)
        and bool(((ids >= 32) & (ids <= 57) & (ids != peer(ids))).all()),
        "ending labels",
    )
    clean = t["states"]["clean"]
    prefix = peer(clean[:, :-1])
    stable = {k: t["tails"][p.label(0, k)] for k in p.CORNERS}
    exact = []

    def measure(_, args):
        x = args[0][:, 0]
        check(x.shape == (64, 2048) and head.bias is None, "vocabulary input")
        exact.append(exact_gap(x, head.weight, ids).cpu().tolist())

    with head.register_forward_pre_hook(measure):
        late_native(layer, lm, head, t)
    check(
        len(exact) == len(p.ARMS) + 2 and exact[0] == exact[-1], "restored projection"
    )
    check(tuple(t["out"]["scores"]) == p.ARMS, "arm order")
    # Second readout was a rolled baseline, last was restoration.
    t["out"]["precise"] = dict(zip(p.ARMS, [exact[0], *exact[2:-1]], strict=True))
    for k, tail in stable.items():
        h = torch.cat((prefix, tail[:, None]), dim=1)
        y = g.st.forward(layer, b, h)
        actual = g.base.output(lm, head, y, b)
        other = t["out"]["scores"][p.label(7, p.FLIP[k])]
        check(
            all(
                actual[name] == [rows[i ^ 1] for i in range(64)]
                for name, rows in other.items()
            ),
            "explicit prefix",
        )
    t["out"]["prefix_checks"] = len(stable)


def run(dest, packed, source, folder, job):
    def operate(layer, slots):
        for t in slots:
            early(layer, t)

    with patch.object(base.cube.prior, "late", late):
        base.execute(p, dest, packed, source, job, "weave", 412, "lattice", operate)


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
