"""Clamp actual four-stream residual writes after the selected pair of value heads."""

from contextlib import ExitStack
from functools import partial

import torch

from experiments.cale import pivot_carry as p
from experiments.cale import pivot_split_gpu as prior
from experiments.cale.causal_stats import check

g = prior.g


def pack(x):
    return x.unflatten(0, (16, 4))


def project(inputs, ids):
    src = pack(inputs[0])
    check(
        src.dtype == torch.bfloat16 and src.equal(src[:1].expand_as(src)), "prehistory"
    )
    out = src.clone()
    z = g.heads(out[:, :, -1])
    x = z[0, :, ids, :].float()
    for j in (1, 2, 3):
        v = ((x + x.roll(-j, 0)) * 0.5).bfloat16()
        for k in range(j, 13, 3):
            z[k, :, ids, :] = v
    z[13:15] = z[1:2].clone()
    z[15, :, ids, :] = 0
    z[15, :, ids, :] = x.bfloat16()
    fixed = [i for i in range(32) if i not in ids]
    check(
        z[:, :, fixed, :].equal(g.heads(src[:, :, -1])[:, :, fixed, :])
        and out[15].equal(src[0])
        and out[:, :, :-1].equal(src[:, :, :-1]),
        "off-target",
    )
    return (out.flatten(0, 1),)


def restore(inputs, out, rec, row, ids):
    y = pack(out).clone()
    x = y[:, :, -1]
    check(
        all(x[1:4].equal(x[k : k + 3]) for k in (4, 7, 10))
        and x[1].equal(x[13])
        and x[1].equal(x[14])
        and x[0].equal(x[15]),
        "seed layout",
    )
    # Restore only the selected checkpoint columns on an independently zeroed matrix.
    w = rec.weights["off" if ids == [18, 19] else "other"]
    restored = g.heads(w.clone())
    check(not restored[:, ids].any(), "columns still live")
    restored[:, ids] = g.heads(rec.weights["back"])[:, ids]
    check(restored.flatten(1).equal(rec.weights["back"]), "checkpoint columns")
    replay = pack(g.linear(inputs[0], restored.flatten(1)))
    check(replay.equal(y), "checkpoint replay")
    x[13] = replay[13, :, -1]
    x[14] = x[0]
    row["seed"] = g.norm(x[1:4].float() - x[0].float()).tolist()
    prior.stamp(x, row, [0, 1, 2, 3, 13, 14, 15])
    return y.flatten(0, 1)


def write(value, gain):
    check(
        value.shape[0] == gain.shape[0] == 64 and gain.shape[-1] == 4, "stream layout"
    )
    return (value[:, -1, :, None] * gain[:, -1, None, :]).transpose(-1, -2).flatten(-2)


def held(x, is_attention):
    z = pack(x).clone()
    # 4..6 freeze both. 7..9 freeze attention, 10..12 freeze expert writes.
    index = [4, 5, 6, *(range(7, 10) if is_attention else range(10, 13))]
    distances = g.norm(z[index].float() - z[:1].float())
    z[index] = z[0:1].clone().expand_as(z[index])
    return z.flatten(0, 1), distances


def patch_layer(layer, h, i, row, run):
    cache = {}

    def gains(_, args, out):
        check(out[1][:, -1].equal(args[0][:, -1]), "attention residual")
        cache["ag"] = out[2]

    def attention(_, args, out):
        cache["attention"] = write(
            out[0] if isinstance(out, tuple) else out, cache["ag"]
        )

    def before(_, args):
        check(len(args) == 1 and not cache.get("patched", False), "feed-forward entry")
        x = args[0]
        u = h[:, -1].to(x.device)
        a = cache["attention"]
        check((u + a).equal(x[:, -1]), "attention operands")
        cache["patched"] = True
        if i == 34:
            z = pack(x[:, -1])
            check(all(z[1:4].equal(z[k : k + 3]) for k in (4, 7, 10)), "seed differs")
            cache["value"] = x[:, -1].clone()
            return None
        fixed, amount = held(a, True)
        cache["attention_distance"] = amount
        cache["value"] = u + fixed
        changed = x.clone()
        changed[:, -1] = cache["value"]
        return (changed,)

    def mix(_, args, out):
        check(args[0][:, -1].equal(cache["value"]), "changed MLP input")
        # Qwen4 returns the actual residual operand as output 1 of the gate.
        # It includes the earlier attention clamp when the path is frozen.
        check(out[1][:, -1].equal(cache["value"]), "MLP residual")
        cache["residual"] = out[1][:, -1].clone()
        cache["mg"] = out[2]

    def experts(_, args, out):
        cache["mlp"] = write(out, cache["mg"])

    att = (
        layer.self_attn
        if layer.layer_type == "indexed_attention"
        else layer.linear_attn
    )
    with ExitStack() as stack:
        for mod, callback in (
            (layer.attn_hyper_connection, gains),
            (att, attention),
            (layer.mlp_hyper_connection, mix),
            (layer.mlp, experts),
        ):
            stack.enter_context(mod.register_forward_hook(callback))
        stack.enter_context(
            layer.mlp_hyper_connection.register_forward_pre_hook(before)
        )
        raw = run()
    m = cache["mlp"]
    check((cache["residual"] + m).equal(raw[:, -1]), "MLP operands")
    fixed, amount = held(m, False)

    def bounds(x):
        return [x.amin((1, 2)).tolist(), x.amax((1, 2)).tolist()]

    def summarize(x):
        return bounds(x.reshape(2, 3, 4))

    row.setdefault("clamp", []).append(
        [
            i,
            None if i == 34 else summarize(cache["attention_distance"]),
            summarize(amount),
        ]
    )
    result = raw.clone()
    result[:, -1] = cache["value"] + fixed
    check(
        pack(result)[:4].equal(pack(raw)[:4])
        and pack(result)[13:].equal(pack(raw)[13:]),
        "live path changed",
    )
    return result


def step(study, lm, head, layer, b, h, group, row, i, at, receive, basis, *, rec):
    def run():
        if i in p.LAYERS:
            return receive(layer, b, h, at, i, None, row, intervention=prior.native)
        return g.a.st.forward(layer, b, h)

    if i < 34:
        nxt = run()
        check(pack(nxt).equal(pack(nxt)[:1].expand_as(pack(nxt))), "premature")
        return nxt
    with ExitStack() as stack:
        if i == 34:
            ids = p.HEADS[study.name]
            op = layer.linear_attn.out_proj
            stack.enter_context(
                op.register_forward_pre_hook(lambda mod, args: project(args, ids))
            )
            stack.enter_context(
                op.register_forward_hook(
                    lambda mod, args, out: restore(args, out, rec, row, ids)
                )
            )
        nxt = patch_layer(layer, h, i, row, run)
    z = pack(nxt)
    check(
        z[0].equal(z[14])
        and z[0].equal(z[15])
        and z[1].equal(z[13])
        and z[:, :, :-1].equal(z[:1, :, :-1].expand_as(z[:, :, :-1])),
        "downstream restoration",
    )
    return nxt


if __name__ == "__main__":
    args = vars(g.a.base.cli().parse_args())
    name = {"pivot-" + t[0]: k for k, t in p.GROUPS.items()}[args["dest"].name]
    rec = prior.Recorder()
    g.a.run(
        **args,
        study=p.Study(name),
        key="carry",
        step=partial(step, rec=rec),
        recorder=rec,
    )
