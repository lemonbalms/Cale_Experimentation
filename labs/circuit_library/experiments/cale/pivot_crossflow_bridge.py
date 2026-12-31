"""Factor the exact layer 35 write and translate head changes across matched cues."""

import torch

from experiments.cale import pivot_chicory_bridge as br
from experiments.cale import pivot_crossflow as p
from experiments.cale import pivot_crossflow_prefix as pre
from experiments.cale.causal_stats import check

st, prev = br.st, br.prev


def rotate(x, axis):
    check(x.size(axis) % 2 == 0, "even rotation")
    a, b = x.chunk(2, axis)
    return torch.cat((b, -a), axis)


def motions(d):
    # Exchange streams, feature coordinates, or both. The two rotations commute.
    z = d.reshape(len(d), 4, 2048)
    cross = rotate(z, 1)
    inner = rotate(z, 2)
    joint = rotate(cross, 2)
    check(
        joint.equal(rotate(inner, 1)) and cross.flatten(1).equal(rotate(d, 1)),
        "stream order",
    )
    return torch.stack([z, cross, -cross, inner, -inner, joint, -joint]).flatten(2)


def span(values, delta):
    # Gram-Schmidt on the two unscaled projections for each prompt.
    x, y = values.double().unbind(1)
    u = x / x.norm(dim=-1, keepdim=True)
    z = y - (u * y).sum(-1, keepdim=True) * u
    norms = z.norm(dim=-1, keepdim=True)
    v = z / norms.clamp_min(1e-12)
    v = torch.where(norms < 1e-10, 0.0, v)
    axes = torch.stack((u, v), 1)
    check(
        torch.isfinite(axes).all() and (u * v).sum(-1).abs().max() < 1e-7, "value basis"
    )
    a = delta.reshape(len(delta), len(values), 4, -1).double()
    energy = a.square().sum((-1, -2))
    retained = (a @ axes.transpose(-1, -2)).square().sum((-1, -2))
    check((retained <= energy * (1 + 1e-7)).all(), "span energy")
    return torch.stack((energy, retained), -1).transpose(0, 1).tolist()


def crossing(data, donor):
    x = data["y"][:, -1]
    y = br.source(data, donor)
    paths = {}
    for key, a, b in (
        ("native", data, data),
        ("swap", donor, donor),
        ("value", donor, data),
        ("gain", data, donor),
    ):
        paths[key] = (data["start"] + pre.product(a["value"], b["gain"])) + data["mlp"]
    check(
        paths["native"].equal(x) and paths["swap"].equal(y), "full factor restoration"
    )
    x, y = x.cuda(), y.cuda()
    move = motions(y.double() - x.double())
    states = br.match(x.double(), move, x.dtype)
    check(states[0].equal(y), "treatment")
    labels = [k + s for k in p.ROTATIONS for s in ("R", "L")]
    paths.update(zip(labels, states[1:].cpu(), strict=True))
    delta = states.double() - x.double()
    gram = delta.transpose(0, 1) @ delta.permute(1, 2, 0)
    geo = [gram[z::2].sum(0).tolist() for z in (0, 1)]
    values = torch.stack((data["value"], donor["value"]), 1).cuda()
    return paths, geo, span(values, delta)


def prepare(layer, t, other):
    check(
        t["n"] ^ 1 == other["n"]
        and t["b"][0]["x"][:, 40:56:3].equal(other["b"][0]["x"][:, 40:56:3]),
        "same letters",
    )
    base = t["input"]
    br.permute(layer, t)
    reference = t.pop("permuted")
    paths, g, energies = crossing(base, other["input"])
    x = base["y"].cuda()
    inputs = {}
    after = {}
    with br.reuse(layer):
        for k, start in paths.items():
            h = prev.old.replace_last(x, start.cuda())
            if k in ("native", "swap"):
                captured = []

                def see(_, args, store=captured):
                    store.append(prev.last(args[0]).clone())

                with layer.linear_attn.out_proj.register_forward_pre_hook(see):
                    y, r = br.take(layer, t["b"][0], h, False)
                check(
                    len(captured) == 1 and br.compose(start.cuda(), r).equal(y[:, -1]),
                    "layer 36 reconstruction",
                )
                inputs[k] = captured[0]
            else:
                y = st.forward(layer, t["b"][0], h)
            check(y[:, :-1].equal(reference[:, :-1]), "source prefix")
            if k == "native":
                check(
                    reference.equal(y) and inputs[k].equal(t["head"]),
                    "permuted layer 36",
                )
            after[k] = y[:, -1].cpu()
    t["y"] = reference.cpu()
    t["last"] = after
    t["mediator"] = inputs
    t["start"] = paths["swap"]
    t["out"] = {"geometry": {"source": g}, "span": energies}


def transfer(recipient, source, edited):
    delta = edited.double() - source.double()
    target = (recipient.double() + delta).to(recipient.dtype)
    error = (target.double() - recipient.double() - delta).square().sum(-1)
    energy = delta.square().sum(-1)
    return target, torch.stack([energy, error], -1).tolist()


def mediate(layer, t, group):
    i = t["n"] % 8
    cue = group[i ^ 1]["head"]
    states = t["last"]
    inputs = t["mediator"]
    ref = t["y"].cuda()
    x = t["input"]["y"].cuda()
    changed = prev.old.replace_last(x, t["start"].cuda())
    candidates = {"native": x, "swap": changed}
    geo = t["out"]["geometry"]
    t["out"]["coupling"] = br.coupling(inputs["native"], inputs["swap"], cue)
    cols = br.columns(22)
    errors = {}
    with br.reuse(layer):

        def run(base, k, block):
            seen = []

            def replace(_, args):
                check(prev.last(args[0]).equal(inputs[base]), "fixed mediator")
                seen.append(True)
                return (br.intervene(args[0], k, block), *args[1:])

            with layer.linear_attn.out_proj.register_forward_pre_hook(replace):
                y = st.forward(layer, t["b"][0], candidates[base])
            check(len(seen) == 1 and y[:, :-1].equal(ref[:, :-1]), "preserved prefix")
            return y[:, -1].cpu()

        for kind, base, donor in (
            ("put", "native", inputs["swap"]),
            ("hold", "swap", inputs["native"]),
            ("cue", "native", cue),
        ):
            start = inputs[base][:, cols]
            controls, geo[kind] = br.rotated(start, donor[:, cols])
            for suffix, arm in zip(
                ("" if kind == "cue" else "22", "R", "L"), controls, strict=True
            ):
                states[kind + suffix] = run(base, 22, arm)
            if kind != "cue":
                for k in (21, 23):
                    states[kind + str(k)] = run(base, k, donor[:, br.columns(k)])
                check(run(base, 22, start).equal(states[base]), "head restored")
        for which in range(4):
            peer = group[i ^ (2 * which)]
            check(
                t["b"][0]["x"][:, 40:56:3].equal(peer["b"][0]["x"][:, 40:56:3])
                and t["b"][0]["x"][:, 23].equal(peer["b"][0]["x"][:, 23]),
                "crossed pairing",
            )
            source = peer["mediator"]
            arm, err = transfer(
                inputs["native"][:, cols],
                source["native"][:, cols],
                source["swap"][:, cols],
            )
            if which:
                name = p.CROSS[which - 1]
                states[name] = run("native", 22, arm)
                errors[name] = err
            else:
                check(
                    arm.equal(inputs["swap"][:, cols])
                    and run("native", 22, arm).equal(states["put22"]),
                    "self transfer",
                )
        check(st.forward(layer, t["b"][0], x).equal(ref), "layer 36 recovery")
    check(set(states) == set(p.NAMES), "interventions")
    t["out"].update(errors=errors, checked=len(states))
    t["frozen"] = states.copy()


def block(layer, group):
    check(
        len(group) == 8
        and group[0]["n"] % 8 == 0
        and all(t["n"] == group[0]["n"] + i for i, t in enumerate(group)),
        "block",
    )
    for i, t in enumerate(group):
        prepare(layer, t, group[i ^ 1])
    for t in group:
        mediate(layer, t, group)
    for t in group:
        for k in ("input", "head", "mediator", "start"):
            t.pop(k)
