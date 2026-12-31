"""Decompose paired head writes and test signed transfer across endpoint identities."""

import torch

from experiments.cale import pivot_estuary as p
from experiments.cale import pivot_tributary_bridge as prev_bridge
from experiments.cale import pivot_tributary_prefix as pre
from experiments.cale.causal_stats import check

br, st, prev = prev_bridge.br, prev_bridge.st, prev_bridge.prev
project = prev_bridge.project


def parts(h, opp):
    x, y = h.double(), opp.double()
    common, signed = (x + y) / 2, (x - y) / 2
    check(
        (common + signed).equal(x) and (common - signed).equal(y),
        "factor reconstruction",
    )
    return common, signed


def factorial(w, operator, h, opp):
    cols, mask, restored = operator
    x, y = [z.index_select(1, cols) for z in (h, opp)]
    c, d = parts(x, y)
    choices = (c + d, c, c - d, d, torch.zeros_like(c), -d)
    inputs = [h.index_copy(1, cols, v.to(h.dtype)) for v in choices]
    inputs.extend([opp, opp.index_copy(1, cols, x)])
    check(inputs[0].equal(h) and inputs[2].index_select(1, cols).equal(y), "endpoints")
    result = project(w, *inputs)
    check(result.equal(project(restored, *inputs)), "weight restoration")
    blocked = project(mask, *inputs)
    check(
        all(z.equal(result[4]) for z in blocked[:6]) and blocked[6].equal(blocked[7]),
        "masked projection",
    )
    return dict(zip((*p.FACTORS, "all", "omit"), result, strict=True))


def signed_projection(w, cols, h, opp, gain):
    _, d = parts(h.index_select(1, cols), opp.index_select(1, cols))
    v = d @ w.index_select(1, cols).double().T
    return (v[:, None, :] * gain.double()[:, :, None]).flatten(1)


def transport(origin, native, main, peer):
    # Match each shift after BF16 rounding. The saved Gram includes the native
    # reference and both signs of treatment, peer, within and between controls.
    mid = origin.double()
    ref = native.double() - mid
    radius = ref.norm(dim=1, keepdim=True)
    check(bool((radius > 0).all()), "empty home")

    def scale(x):
        n = x.norm(dim=1, keepdim=True)
        check(bool((n > 0).all()), "empty transfer")
        return x * (radius / n)

    a, b = scale(main), scale(peer)
    rot = prev_bridge.cross.motions(a)
    moves = torch.stack((ref, a, -a, b, -b, rot[3], rot[4], rot[1], rot[2]))
    points = br.match(mid, moves, origin.dtype)
    check(points[0].equal(native), "home reference")
    step = (points.double() - mid).transpose(0, 1)
    gram = step @ step.transpose(1, 2)
    return points[1:], [gram[z::2].sum(0).tolist() for z in (0, 1)]


def source_indices(i, key):
    n = i if key == "home" else p.donor(i, key in ("novel", "novelRev"))
    return n, n ^ 1, key in ("reversed", "novelRev")


def writes(w, ops, trials, i):
    data = trials[i]["input"]
    h = data["heads"].cuda()
    y = trials[i ^ 1]["input"]
    values = factorial(w, ops["1"], h, y["heads"].cuda())
    check(
        values["native"].equal(data["value"].cuda())
        and values["all"].equal(y["value"].cuda()),
        "intact endpoints",
    )
    gain = data["gain"].cuda()
    base = data["x"][:, -1].cuda()
    starts = {k: base + pre.old.product(v, gain) for k, v in values.items()}
    mid = starts["mid"]
    ref = starts["native"].double() - mid.double()
    geometry = {}
    for key in p.SOURCES:
        u, v, rev = source_indices(i, key)
        xy = [trials[n]["input"]["heads"].cuda() for n in (u, v)]
        if rev:
            xy = [x.view(32, 2, -1).flip(1).reshape_as(x) for x in xy]
        main = ref if key == "home" else signed_projection(w, ops["1"][0], *xy, gain)
        peer = signed_projection(w, ops["1Peer"][0], *xy, gain)
        points, geometry[key] = transport(mid, starts["native"], main, peer)
        for name, point in zip(
            ("P", "N", "6P", "6N", "RP", "RN", "BP", "BN"), points, strict=True
        ):
            starts[key + name] = point
    check(
        set(starts) == set(p.NAMES) and starts["homeP"].equal(starts["native"]),
        "home anchor",
    )
    return starts, geometry


def replay(layer, trials, i, operators):
    t = trials[i]
    donor = i >= p.HOLDOUT
    b, rb = t["b"]
    check(
        b["x"][:, 40:56:3].equal(trials[i ^ 1]["b"][0]["x"][:, 40:56:3]), "same letters"
    )
    w = layer.self_attn.o_proj.weight
    d = t["input"]
    if donor:
        starts = {
            "native": d["x"][:, -1].cuda()
            + pre.old.product(d["value"].cuda(), d["gain"].cuda())
        }
        geometry = {}
    else:
        starts, geometry = writes(w, operators, trials, i)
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
        # Only the last input to the MLP changes. All compared projected writes
        # use the exact checkpoint factor and the original four gains.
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
    if not donor:
        check(
            live["native"].equal(live["homeP"])
            and fixed["native"].equal(fixed["homeP"]),
            "anchor replay",
        )
    # Keep the small head and projection endpoints for the opposite cue.
    for k in ("x", "y", "gain", "mlp"):
        d.pop(k)
