"""Measure native and matched sibling controls at the same recipient residual."""

import torch

from experiments.cale import pivot_fjord as p
from experiments.cale import pivot_fjord_attention as attention
from experiments.cale import pivot_tributary_bridge as base
from experiments.cale.causal_stats import check

pre, br, st, prev = base.pre, base.br, base.st, base.prev


def controls(anchor, point, sibling):
    origin = anchor.double()
    d = point.double() - origin
    rot = base.cross.motions(d)[[0, 3, 4, 1, 2]]
    norm = sibling.norm(dim=1, keepdim=True)
    dose = d.norm(dim=1, keepdim=True)
    missing = (norm == 0) & (dose > 0)
    scaled = sibling * (dose / norm.clamp_min(1e-30))
    points = br.match(origin, torch.cat([rot, scaled[None]]), anchor.dtype)
    check(points[0].equal(point), "unchanged treatment")
    diff = (points.double() - origin).transpose(0, 1)
    g = diff @ diff.transpose(1, 2)
    return points[1:], [
        {"gram": g[z::2].sum(0).tolist(), "missing": int(missing[z::2].sum())}
        for z in (0, 1)
    ]


def writes(d, values):
    x = d["x"][:, -1].cuda()
    gain = d["gain"].cuda()
    starts = {k: x + pre.old.product(v, gain) for k, v in values.items()}
    check(values["native"].equal(d["value"].cuda()), "original projection")
    geometry = {}
    for act in p.ACTIONS:
        start, end = p.contrast(7, act)
        a, b = p.contrast(6, act)
        if act.startswith("omit"):
            start, end = end, start
            a, b = b, a
        points, geometry[act] = controls(
            starts[start], starts[end], starts[b].double() - starts[a].double()
        )
        for suffix, v in zip(("R", "L", "B", "C", "matched"), points, strict=True):
            starts[act + suffix] = v
    check(set(starts) == set(p.NAMES), "all controls")
    return starts, geometry


def layer35(layer, t, values, *, prepare=writes):
    d = t.pop("input")
    b, rb = t["b"]
    starts, geometry = prepare(d, values)
    x = d["x"].cuda()
    h = d["heads"].cuda()
    fixed = {k: (v + d["mlp"].cuda()).cpu() for k, v in starts.items()}
    check(fixed["native"].equal(d["y"]), "native MLP")
    perm = st.forward(layer, rb, x.roll(17, 0))
    captured = []

    def take(_, args, out):
        captured.append((prev.last(args[0]), prev.last(out)))

    with br.reuse(layer):
        with layer.self_attn.o_proj.register_forward_hook(take):
            native, r = br.take(layer, b, x, False)
        check(
            len(captured) == 1
            and captured[0][0].equal(h)
            and captured[0][1].equal(d["value"].cuda())
            and r["before"].equal(starts["native"])
            and native[:, -1].cpu().equal(d["y"])
            and native.roll(17, 0).equal(perm),
            "native layer 35",
        )
        live = {"native": native[:, -1].cpu()}
        for name in (*tuple(starts)[1:], "native"):
            seen = []

            def apply(_, args, name=name):
                check(args[0][:, -1].equal(starts["native"]), "recipient residual")
                return (prev.old.replace_last(args[0], starts[name]), *args[1:])

            def verify(_, args, out, seen=seen):
                seen.append(out[1][:, -1].clone())

            op = layer.mlp_hyper_connection
            with op.register_forward_pre_hook(apply), op.register_forward_hook(verify):
                y = st.forward(layer, b, x)
            check(
                len(seen) == 1
                and seen[0].equal(starts[name])
                and y[:, :-1].equal(native[:, :-1]),
                "residual replay",
            )
            if name == "native":
                check(y.equal(native), "restored layer 35")
            live[name] = y[:, -1].cpu()
        check(st.forward(layer, b, x).equal(native), "unhooked layer 35")
    t["y"] = native.cpu()
    t["last"] = {"live": live, "fixed": fixed}
    t["out"] = {"geometry": geometry, "checked": len(starts)}


def replay(layer, pair, weights):
    check(
        pair[0]["n"] % 2 == 0
        and pair[0]["n"] + 1 == pair[1]["n"]
        and pair[0]["b"][0]["x"][:, 40:56:3].equal(pair[1]["b"][0]["x"][:, 40:56:3]),
        "cue pair",
    )
    inputs = [attention.snapshot(layer, t, weights) for t in pair]
    v = [attention.endpoints(layer, pair, j, inputs[j], inputs[1 - j]) for j in (0, 1)]
    for t, values in zip(pair, v, strict=True):
        layer35(layer, t, values)
