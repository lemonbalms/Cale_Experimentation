"""Patch only the last token, with both head pairs and the full 2x2 in every batch."""

from contextlib import ExitStack
from functools import partial

import torch

from experiments.cale import pivot_carry_gpu as carry
from experiments.cale import pivot_dispatch as p
from experiments.cale.causal_stats import check

g, pack = carry.g, carry.pack
TARGET = [1, 2, 3, 4, 9, 11, 13, 14]
CONTROL = [5, 6, 7, 8, 10, 12]
FACTORS = list(range(1, 9))


def project(inputs, shift):
    src = pack(inputs[0])
    check(
        src.dtype == torch.bfloat16 and src.equal(src[:1].expand_as(src)),
        "same prehistory",
    )
    out = src.clone()
    z = g.heads(out[:, :, -1])
    for name, slots in (("target", TARGET), ("control", CONTROL)):
        ids = p.HEADS[name]
        x = z[0, :, ids, :].float()
        mixed = ((x + x.roll(-shift, 0)) * 0.5).bfloat16()
        for slot in slots:
            z[slot, :, ids, :] = mixed
        untouched = [h for h in range(32) if h not in ids]
        check(
            z[slots][:, :, untouched].equal(
                z[:1, :, untouched].expand(len(slots), -1, -1, -1)
            ),
            "unrelated head",
        )
    z[15] = z[1]
    z[15] = z[0]
    check(
        out[0].equal(src[0])
        and out[15].equal(src[0])
        and out[:, :, :-1].equal(src[:, :, :-1]),
        "restored input",
    )
    return (out.flatten(0, 1),)


def restore(inputs, out, rec, row):
    restored = g.heads(rec.weights["off"].clone())
    ids = p.HEADS["target"]
    check(not restored[:, ids].any(), "zeroed checkpoint")
    restored[:, ids] = g.heads(rec.weights["back"])[:, ids]
    check(restored.flatten(1).equal(rec.weights["back"]), "checkpoint")
    x = pack(out).clone()
    replay = pack(g.linear(inputs[0], restored.flatten(1)))
    check(replay.equal(x), "column replay")
    z = x[:, :, -1]
    z[14] = replay[14, :, -1]
    z[13] = z[0]
    check(
        z[TARGET[:-2] + [14]].equal(z[1].expand(len(TARGET) - 1, -1, -1))
        and z[CONTROL].equal(z[5].expand(len(CONTROL), -1, -1)),
        "projection replicas",
    )
    row["seed"] = g.norm(z[[1, 5]].float() - z[:1].float()).tolist()
    carry.prior.stamp(z, row, [0, 1, 5, 13, 14, 15])
    return x.flatten(0, 1)


def replace(x, slots, repair=False):
    """Independent copy. The original flat argument can be shared by the router."""
    z = x.unflatten(0, (16, 4, -1))
    out = z.clone()
    y = out[:, :, -1]
    y[slots] = z[0, :, -1].expand(len(slots), -1, -1)
    if repair:
        y[11:13] = z[:1, :, -1].expand(2, -1, -1)
        y[11:13] = z[11:13, :, -1]
    check(
        out[:, :, :-1].equal(z[:, :, :-1])
        and y[slots].equal(z[0, :, -1].expand(len(slots), -1, -1)),
        "clamp",
    )
    return out.flatten(0, 2)


def dispatch(args):
    x, ids, w = args
    check(
        len(x) % 64 == 0
        and len(x) == len(ids)
        and ids.shape == w.shape
        and ids.shape[1] == 8,
        "eight routes",
    )
    # Input stays clean for fixed and route-only. Indices and weights stay
    # clean for fixed and input-only. Reinsert native values for repairs.
    result = (
        replace(x, [1, 2, 5, 6], True),
        replace(ids, [1, 3, 5, 7], True),
        replace(w, [1, 3, 5, 7], True),
    )
    for a, b in zip(args, result, strict=True):
        # The grouped expert kernel flattens all tokens into the first axis.
        check(
            a.unflatten(0, (16, -1))[9:].equal(b.unflatten(0, (16, -1))[9:]),
            "live input",
        )
    return result


def profile(args):
    """Measure changes in the fully responsive paths before overriding any operand."""
    x, ids, w = [a.unflatten(0, (16, 4, -1))[:, :, -1] for a in args]
    selected = ids[[9, 10]]
    common = (selected[..., None] == ids[0, :, None, :]).any(-1).sum(-1)
    prob = w.new_zeros((3, 4, 256), dtype=torch.float32)
    prob.scatter_(-1, ids[[0, 9, 10]].long(), w[[0, 9, 10]].float())
    return torch.stack(
        (
            8 - common.float(),
            (prob[1:] - prob[:1]).abs().sum(-1),
            g.norm(x[[9, 10]].float() - x[:1].float()),
        ),
        -1,
    ).tolist()


DEFAULT_HELD = {k: FACTORS for k in ("gate", "shared", "gain")}
REPAIRS = ((9, 11), (10, 12), (9, 14))


def restored(z, repairs):
    return all(z[src].equal(z[copy]) for src, copy in repairs)


def patch(
    layer, h, i, row, run, *, held=DEFAULT_HELD, exchange=dispatch, repairs=REPAIRS
):
    trace = {}

    def attention_gate(_, args, out):
        check(out[1][:, -1].equal(args[0][:, -1]), "attention residual")
        trace["ag"] = out[2]

    def attention(_, args, out):
        trace["att"] = carry.write(
            out[0] if isinstance(out, tuple) else out, trace["ag"]
        )

    def before(_, args):
        x = args[0]
        u = h[:, -1].to(x.device)
        a = trace["att"]
        check((u + a).equal(x[:, -1]), "attention addition")
        if i == 34:
            z = pack(x[:, -1])
            check(
                z[TARGET[:-2] + [14]].equal(z[1].expand(len(TARGET) - 1, -1, -1))
                and z[CONTROL].equal(z[5].expand(len(CONTROL), -1, -1)),
                "seed",
            )
            trace["h"] = x[:, -1].clone()
            return None
        trace["h"] = u + a[:4].repeat(16, 1)
        result = x.clone()
        result[:, -1] = trace["h"]
        return (result,)

    def gate(_, args, out):
        check(
            args[0][:, -1].equal(trace["h"]) and out[1][:, -1].equal(trace["h"]),
            "MLP operands",
        )
        y = replace(out[2].flatten(0, 1), held["gain"]).view_as(out[2])
        trace["gain"] = y
        return (out[0], out[1], y)

    def shared(key):
        def change(_, args, out):
            y = replace(out, held[key])
            trace[key] = y.view(64, -1, out.shape[-1])[:, -1]
            return y

        return change

    def pre(_, args):
        check("profile" not in trace, "duplicate dispatch")
        trace["profile"] = profile(args)
        return exchange(args)

    def experts(_, args, out):
        y = out.view(16, 4, -1, out.shape[-1])[:, :, -1]
        check(
            y[0].equal(y[1]) and y[0].equal(y[5]) and restored(y, repairs),
            "routed output",
        )
        trace["expert"] = y.flatten(0, 1)

    def post(_, args, out):
        expected = trace["expert"] + trace["shared"] * torch.sigmoid(trace["gate"])
        check(expected.equal(out[:, -1]), "shared contribution")
        trace["write"] = carry.write(out, trace["gain"])

    m = layer.mlp
    att = (
        layer.self_attn
        if layer.layer_type == "indexed_attention"
        else layer.linear_attn
    )
    with ExitStack() as stack:
        for module, callback in (
            (layer.attn_hyper_connection, attention_gate),
            (att, attention),
            (layer.mlp_hyper_connection, gate),
            (m.shared_expert, shared("shared")),
            (m.shared_expert_gate, shared("gate")),
            (m.experts, experts),
            (m, post),
        ):
            stack.enter_context(module.register_forward_hook(callback))
        stack.enter_context(
            layer.mlp_hyper_connection.register_forward_pre_hook(before)
        )
        stack.enter_context(m.experts.register_forward_pre_hook(pre))
        result = run()
    w = trace["write"]
    check((trace["h"] + w).equal(result[:, -1]), "actual MLP write")
    z = pack(w)
    check(
        z[0].equal(z[1]) and z[0].equal(z[5]) and restored(z, repairs),
        "full write restoration",
    )
    row.setdefault("routes", []).append(
        [i, trace["profile"], g.norm(z[1:11].float() - z[:1].float()).tolist()]
    )
    return result


def step(
    study,
    lm,
    head,
    layer,
    b,
    h,
    group,
    row,
    i,
    at,
    receive,
    basis,
    *,
    rec,
    held=DEFAULT_HELD,
    exchange=dispatch,
    repairs=REPAIRS,
):
    check(b["x"].shape == (64, 64) and at == 43, "five-letter layout")

    def run():
        if i in p.LAYERS:
            # The filter verifier takes an offset 18 tokens from the end.
            return receive(
                layer,
                b,
                h,
                b["x"].shape[1] - 18,
                i,
                None,
                row,
                intervention=carry.prior.native,
            )
        return g.a.st.forward(layer, b, h)

    if i < 34:
        nxt = run()
        check(pack(nxt).equal(pack(nxt)[:1].expand_as(pack(nxt))), "premature")
        return nxt
    with ExitStack() as stack:
        if i == 34:
            op = layer.linear_attn.out_proj
            stack.enter_context(
                op.register_forward_pre_hook(
                    lambda mod, args: project(args, study.shift)
                )
            )
            stack.enter_context(
                op.register_forward_hook(
                    lambda mod, args, out: restore(args, out, rec, row)
                )
            )
        nxt = patch(
            layer, h, i, row, run, held=held, exchange=exchange, repairs=repairs
        )
    z = pack(nxt)
    check(
        z[0].equal(z[13])
        and z[0].equal(z[15])
        and restored(z, repairs)
        and z[:, :, :-1].equal(z[:1, :, :-1].expand_as(z[:, :, :-1])),
        "downstream restoration",
    )
    return nxt


if __name__ == "__main__":
    args = vars(g.a.base.cli().parse_args())
    shift = {"pivot-" + t[0]: k for k, t in p.GROUPS.items()}[args["dest"].name]
    rec = carry.prior.Recorder()
    g.a.run(
        **args,
        study=p.Study(shift),
        key="dispatch",
        step=partial(step, rec=rec),
        recorder=rec,
    )
