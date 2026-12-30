"""Exchange controlled means from four independent forward passes with a single cue."""

import torch

from experiments.cale import pivot_quartet as p
from experiments.cale import pivot_split_gpu as prior
from experiments.cale.causal_stats import check

g, I = prior.g, p.I


def change(inputs, row):
    src = inputs[0].unflatten(0, (16, 4))
    check(
        "edited" not in row
        and src.dtype == torch.bfloat16
        and src.equal(src[:1].expand_as(src)),
        "history",
    )
    out = src.clone()
    z = g.heads(out[:, :, -1])
    for block, ids in (("with", [18, 19]), ("ctrl", [28, 29])):
        base = z[0, :, ids, :].clone()
        f = base.float()
        off = block == "ctrl"
        stem = "ctrl." if off else ""
        z[I[stem + "center"], :, ids, :] = (
            f.mean(0, keepdim=True).expand_as(f).bfloat16()
        )
        z[I[stem + "zero"], :, ids, :] = 0
        others = [f.roll(-j, 0) for j in (1, 2, 3)]
        for j, neighbor in enumerate(others):
            z[I[block + str(j + 1)], :, ids, :] = ((f + neighbor) * 0.5).bfloat16()
            if not off:
                a, b = others[(j + 1) % 3], others[(j + 2) % 3]
                z[I["without" + str(j + 1)], :, ids, :] = ((a + b) * 0.5).bfloat16()
        if not off:
            z[I["rivals"], :, ids, :] = torch.stack(others).mean(0).bfloat16()
            z[-1] = z[I["zero"]]
            z[-1, :, ids, :] = base
    for name, k in I.items():
        ids = [28, 29] if name.startswith("ctrl") else [18, 19]
        fixed = [j for j in range(32) if j not in ids]
        check(z[k, :, fixed, :].equal(z[0, :, fixed, :]), "off-target channel")
    check(
        out[:, :, :-1].equal(src[:, :, :-1])
        and out[0].equal(src[0])
        and out[-1].equal(src[0]),
        "head replay",
    )
    row["edited"] = True
    return (out.flatten(0, 1),)


def trace(out, row):
    z = out.unflatten(0, (16, 4))[:, :, -1]
    check(row.pop("edited") and z[0].equal(z[-1]), "restored output")
    row["distances"] = g.norm(z.float() - z[:1].float()).tolist()
    row["partners"] = [
        g.norm(z[i : i + 3].float() - z[i : i + 3].float().roll(-1, 0)).tolist()
        for i in (1, 4, 9)
    ]
    prior.stamp(z, row, [0, 7, 8, 15])
    return out


def step(study, lm, head, layer, b, h, group, row, i, at, receive, basis):
    if i == 34:
        op = layer.linear_attn.out_proj
        with (
            op.register_forward_pre_hook(lambda module, inputs: change(inputs, row)),
            op.register_forward_hook(lambda module, inputs, out: trace(out, row)),
        ):
            nxt = receive(layer, b, h, at, i, None, row, intervention=prior.native)
    elif i in p.LAYERS:
        nxt = receive(layer, b, h, at, i, None, row, intervention=prior.native)
    else:
        nxt = g.a.st.forward(layer, b, h)
    z = nxt.unflatten(0, (16, 4))
    if i < 34:
        check(z.equal(z[:1].expand_as(z)), "upstream edit")
    check(
        z[0].equal(z[-1]) and z[:, :, :-1].equal(z[:1, :, :-1].expand_as(z[:, :, :-1])),
        "downstream",
    )
    return nxt


if __name__ == "__main__":
    args = vars(g.a.base.cli().parse_args())
    name = {"pivot-" + t[0]: k for k, t in p.GROUPS.items()}[args["dest"].name]
    g.a.run(
        **args, study=p.Study(name), key="quartet", step=step, recorder=prior.Recorder()
    )
