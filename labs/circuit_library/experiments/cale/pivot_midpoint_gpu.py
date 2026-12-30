"""No edits before the final read at 34. Decompose each real pair inside selected heads."""

import torch

from experiments.cale import pivot_midpoint as p
from experiments.cale import pivot_split_gpu as prior
from experiments.cale.causal_stats import check

g, I = prior.g, p.I


def components(x):
    y = x.flip(0)
    m = (x.float() + y.float()) * 0.5
    d = (x.float() - y.float()) * 0.5
    check(m.equal(m.flip(0)) and d.equal(-d.flip(0)), "pair parity")
    # Only the undo slot gets the high-precision sum, never the tested component arms.
    a, b = x.double(), y.double()
    recovered = ((a + b) * 0.5 + (a - b) * 0.5).to(x.dtype)
    check(recovered.equal(x), "unrecoverable source")
    md, dd = m.to(x.dtype), d.to(x.dtype)
    audit = [
        int(((m + d).to(x.dtype) != x).sum()),
        int(((md.float() + dd.float()).to(x.dtype) != x).sum()),
        x.numel(),
    ]
    return (torch.zeros_like(x), md, dd, y), recovered, audit


def split(inputs, row):
    x = g.pack(inputs[0])
    check(
        "precision" not in row
        and x.dtype == torch.bfloat16
        and x.equal(x[:1].expand_as(x)),
        "input history",
    )
    edited = x.clone()
    z = g.heads(edited[:, :, :, -1])
    row["precision"] = {}
    for k, ids in p.BLOCKS.items():
        values, recovered, audit = components(z[0, :, :, ids, :])
        row["precision"][k] = audit
        for mode, value in zip(p.MODES, values, strict=True):
            j = I[k + "." + mode]
            z[j, :, :, ids, :] = value
            others = [h for h in range(32) if h not in ids]
            check(z[j, :, :, others, :].equal(z[0, :, :, others, :]), "off-target head")
        if k == "pair":
            z[I["undo"]] = z[I["pair.zero"]]
            z[I["undo"], :, :, ids, :] = recovered
    check(
        edited[0].equal(x[0])
        and edited[0].equal(edited[-1])
        and edited[:, :, :, :-1].equal(x[:, :, :, :-1]),
        "reassembly",
    )
    return (edited.flatten(0, 2),)


def controls(out, row):
    y = g.pack(out).clone()
    z = y[:, :, :, -1]
    check(
        z[13:16].equal(z[:1].expand_as(z[13:16])) and "projection" not in row,
        "initial control",
    )
    x = z[0].float()
    projection = {}
    for block in p.BLOCKS:
        zero, mid, delta, swap = (z[I[block + "." + mode]].float() for mode in p.MODES)
        projection[block] = torch.stack(
            [
                g.norm(x - zero),
                g.norm(x - mid),
                g.norm(x - delta),
                g.norm(x - swap),
                g.norm(mid - zero),
                g.norm(delta - zero),
                g.norm(swap - mid),
                g.norm((x - mid) - (delta - zero)),
            ],
            -1,
        ).tolist()
    row["projection"] = projection
    center = z[I["pair.mid"]]
    goal = x - center.float()
    rotation = g.a.edge.rotate(goal)
    direction = torch.stack([rotation, -rotation])
    axis = goal / g.norm(goal).clamp_min(1e-20)[..., None]
    fixed, before, after = g.control.matched(
        center.expand_as(direction), direction, goal.expand_as(direction), axis
    )
    z[13:15] = fixed
    actual = z[13:15].float() - center.float()
    reread = torch.stack(
        [g.norm((z[0].float() - center.float()).expand_as(direction)), g.norm(actual)],
        -1,
    )
    check(reread.equal(after[..., :2]), "control readback")
    row["controls"] = [before.tolist(), after.tolist()]
    row["layout"] = reread.tolist()
    row["turn_distance"] = g.norm(z[13:15].float() - x).tolist()
    check(
        z[0].equal(z[15]) and y[:, :, :, :-1].equal(g.pack(out)[:, :, :, :-1]),
        "control location",
    )
    prior.stamp(
        z, row, [0, I["pair.zero"], I["pair.mid"], I["pair.delta"], I["pair.swap"], 15]
    )
    return y.flatten(0, 2)


def step(study, lm, head, layer, b, h, group, row, i, at, receive, basis):
    if i == 34:
        op = layer.linear_attn.out_proj
        with (
            op.register_forward_pre_hook(lambda module, inputs: split(inputs, row)),
            op.register_forward_hook(lambda module, inputs, out: controls(out, row)),
        ):
            nxt = receive(layer, b, h, at, i, None, row, intervention=prior.native)
    elif i in p.LAYERS:
        nxt = receive(layer, b, h, at, i, None, row, intervention=prior.native)
    else:
        nxt = g.a.st.forward(layer, b, h)
    z = g.pack(nxt)
    if i < 34:
        check(z.equal(z[:1].expand_as(z)), "pre-intervention change")
    check(
        z[0].equal(z[-1])
        and z[:, :, :, :-1].equal(z[:1, :, :, :-1].expand_as(z[:, :, :, :-1])),
        "downstream restoration",
    )
    return nxt


if __name__ == "__main__":
    args = vars(g.a.base.cli().parse_args())
    check(args["dest"].name == "pivot-344", "study directory")
    g.a.run(**args, study=p, key="midpoint", step=step, recorder=prior.Recorder())
