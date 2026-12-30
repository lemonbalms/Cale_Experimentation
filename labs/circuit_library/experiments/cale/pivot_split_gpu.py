"""Fixed paired interventions on Qwen4's final 34.out_proj. No fitted head choice."""

from contextlib import nullcontext
from functools import partial
from unittest.mock import patch

import torch

from experiments.cale import pivot_alignment_gpu as aligned
from experiments.cale import pivot_conduit_gpu as g
from experiments.cale import pivot_split as p
from experiments.cale.causal_stats import check


def variants(w, source):
    check(
        w.shape == (2048, 4096)
        and w.dtype == source.dtype == torch.bfloat16
        and w.equal(source),
        "projection source",
    )
    z = g.heads(w)
    out = {}
    for name, ids in p.BLOCKS.items():
        edited = z.clone()
        edited[:, ids] = 0
        rest = [i for i in range(32) if i not in ids]
        check(
            edited[:, rest].equal(z[:, rest])
            and not edited[:, ids].any()
            and not edited.equal(z),
            "column boundary",
        )
        out[name] = edited.flatten(1)
    back = g.heads(out["off"].clone())
    back[:, p.BLOCKS["off"]] = g.heads(source)[:, p.BLOCKS["off"]]
    out["back"] = back.flatten(1)
    check(out["back"].equal(w), "physical restoration")
    return out


class Recorder:
    def observe(self, *args):
        return nullcontext()

    def freeze(self, i, layer, source, index, entry):
        if i != 34:
            return
        w = layer.linear_attn.out_proj.weight.detach()
        stored = g.a.edge.pack_model.tensor(source, index, p.p.KEY).to(w.device)
        self.weights = variants(w, stored)
        entry["columns"] = {
            k: g.digest(x) for k, x in {"source": w, **self.weights}.items()
        }


def stamp(z, row, ids):
    check("endpoints" not in row, "double projection")
    # Fixed ordering within each batch irrespective of slots used for other arms.
    row["endpoints"] = [g.digest(z[i].contiguous()) for i in ids]


def transplant(inputs):
    x = inputs[0]
    copy = g.pack(x).clone()
    check(copy.equal(copy[:1].expand_as(copy)), "native history not identical")
    z = g.heads(copy[:, :, :, -1])
    source = z[0].flip(0)
    z[1] = source
    for arm, which in [(2, "off"), (4, "h18"), (5, "h19"), (6, "other")]:
        ids = p.BLOCKS[which]
        z[arm, :, :, ids, :] = source[:, :, ids, :]
    ids = p.BLOCKS["off"]
    z[3] = source
    z[3, :, :, ids, :] = z[0, :, :, ids, :]
    z[13] = z[3]
    z[13, :, :, ids, :] = source[:, :, ids, :]
    check(
        z[13].equal(source) and copy[:, :, :, :-1].equal(g.pack(x)[:, :, :, :-1]),
        "swap position",
    )
    return (copy.flatten(0, 2),)


def replace(inputs, out, weights, row):
    x = inputs[0]
    y = g.pack(out).clone()
    z = y[:, :, :, -1]
    base = z[0]
    check(z[1].equal(base.flip(0)) and z[13].equal(z[1]), "full transplant")
    delta = z[2].float() - base.float()
    turn = g.a.edge.rotate(delta)
    unit = delta / g.norm(delta).clamp_min(1e-20)[..., None]
    fixed, before, after = g.control.matched(
        base.expand(2, *base.shape),
        torch.stack([turn, -turn]),
        delta.expand(2, *delta.shape),
        unit,
    )
    z[7:9] = fixed
    row["controls"] = [before.tolist(), after.tolist()]
    for i, name in ((9, "off"), (10, "other"), (11, "h18"), (12, "h19"), (14, "back")):
        alt = g.pack(g.linear(x, weights[name]))
        if name == "back":
            check(alt.equal(g.pack(out)), "weight replay")
        z[i] = alt[i, :, :, -1]
    check(
        z[14].equal(base)
        and z[15].equal(base)
        and y[:, :, :, :-1].equal(g.pack(out)[:, :, :, :-1]),
        "native restore",
    )
    row["damage"] = g.norm(z.float() - base.float()).tolist()
    stamp(z, row, (0, 9, 10))
    return y.flatten(0, 2)


def native(kernel, kernels, start, y, run):
    z = run(kernel, y)
    check(z.equal(run(kernels["restore"], y)), "intact filter")
    # Zero intervention and projection. Norm of the intact V at the monitored row.
    n = g.norm(g.pack(z)[:, :, :, start:, -2].float())
    zero = torch.zeros_like(n)
    return z, torch.stack([zero, n, zero], -1)


def step(study, lm, head, layer, b, h, group, row, i, at, receive, basis, *, rec):
    args = (lm, head, layer, b, h, group, row, i, at, receive, basis)
    if i < 34:
        return g.step(aligned.upstream, *args, rec=rec)
    if study.name == "split":
        if i != 34:
            return g.step(study, *args, rec=rec)
        physical = g.physical

        def compare(study, x, y, rec, row):
            changed = physical(study, x, y, rec, row)
            stamp(g.pack(changed)[:, :, :, -1], row, (0, 13, 14))
            return changed

        with patch.object(g, "physical", compare):
            return aligned.step(study, *args, rec=rec)

    if i == 34:
        z = g.pack(h)
        check(
            z[0].equal(z[15]) and z[1:15].equal(z[1:2].expand_as(z[1:15])),
            "upstream duplication",
        )
        row["discarded"] = [record[1][1:15] for record in row["reads"]]
        for record in row["reads"]:
            record[1][1:15] = [record[1][0]] * 14
        h = z[0:1].repeat(16, 1, 1, 1, 1).flatten(0, 2)
        op = layer.linear_attn.out_proj
        with (
            op.register_forward_pre_hook(lambda module, inputs: transplant(inputs)),
            op.register_forward_hook(
                lambda module, inputs, out: replace(inputs, out, rec.weights, row)
            ),
        ):
            nxt = receive(layer, b, h, at, i, None, row, intervention=native)
    elif i in p.LAYERS:
        nxt = receive(layer, b, h, at, i, None, row, intervention=native)
    else:
        nxt = g.a.st.forward(layer, b, h)
    z = g.pack(nxt)
    check(
        z[1].equal(z[13])
        and z[0].equal(z[14])
        and z[0].equal(z[15])
        and z[:, :, :, :-1].equal(z[:1, :, :, :-1].expand_as(z[:, :, :, :-1])),
        "paired downstream replay",
    )
    return nxt


if __name__ == "__main__":
    args = vars(g.a.base.cli().parse_args())
    name = {"pivot-" + groups[0]: key for key, groups in p.GROUPS.items()}[
        args["dest"].name
    ]
    study = p.Study(name)
    rec = Recorder()
    g.a.run(**args, study=study, key=name, step=partial(step, rec=rec), recorder=rec)
