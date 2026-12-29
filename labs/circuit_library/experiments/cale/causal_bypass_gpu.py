"""Cross skip and gated-attention branches at the L39 MLP input with fixed prefix."""

import torch

from experiments.cale import causal_bypass as p
from experiments.cale import causal_ramp_gpu as old
from experiments.cale import region_runtime as rt
from experiments.cale.causal_stats import check


def chunks(z):
    return dict(zip(p.ARMS, z.chunk(len(p.ARMS)), strict=True))


def cross(mid, residual, update, log):
    # Cache the pre-addition terms, not mid minus residual (lossy in BF16).
    d = chunks(mid)
    r = chunks(residual)
    a = chunks(update)
    for k in ("base", "via", "last", "cut", "open", "reset"):
        check(torch.equal(d[k][:, -1:], r[k] + a[k]), "sum mismatch")
    for name, src in p.ORIGIN.items():
        check(torch.equal(d[name], d[src]), "branch not pristine")
    for prefix, x, y in (("", "base", "last"), ("r", "via", "cut")):
        check(torch.equal(d[x][:, :-1], d[y][:, :-1]), "pre-attention leak")
        check(
            torch.equal(r[y], r["via" if x == "base" else "base"]),
            "wrong carried state",
        )
        # Change exactly one of the two summands before the remaining nonlinear computation.
        for k, target in (("skip", r[y] + a[x]), ("attn", r[x] + a[y])):
            name = prefix + k
            d[name][:, -1:] = target
            rt.rotated(d, log, name, x, old.S)
            inv = prefix + "undo_" + ("attn" if k == "skip" else "skip")
            d[inv] = d[name]
            rt.rotated(d, log, inv, y, old.S)
            del d[inv]
        for k in ("skip", "attn"):
            name = prefix + k
            inv = prefix + "undo_" + k
            for rot in p.ROT:
                for key in (name + "_" + rot, inv + "_" + rot):
                    mid.chunk(len(p.ARMS))[p.ARMS.index(key)][:, -1:] = d[key][:, -1:]
        restored = r[x] + a[x]
        check(torch.equal(restored, d[x][:, -1:]), "restoration failed")
        log.setdefault("branches", {})[y] = {
            "skip": rt.rt.length(r[y].double() - r[x].double()).tolist(),
            "attn": rt.rt.length(a[y].double() - a[x].double()).tolist(),
            "sum": rt.rt.length(d[y][:, -1:].double() - d[x][:, -1:].double()).tolist(),
        }


def final_forward(layer, run, h, log, *, intervene=cross):
    check(
        layer.layer_type == "indexed_attention" and layer.ple is None,
        "unexpected layer",
    )
    parts = {}

    def capture_split(_, args, out):
        _, x, g = out
        parts["residual"] = x[:, -1:].clone()
        parts["gate"] = g[:, -1:].clone()

    def capture_write(_, args, out):
        parts["update"] = (
            out[0][:, -1:].unsqueeze(-2) * parts["gate"].unsqueeze(-1)
        ).flatten(-2)

    def splice(_, args):
        check("applied" not in parts, "duplicate splice")
        intervene(args[0], parts["residual"], parts["update"], log)
        parts["applied"] = True

    hooks = [
        layer.attn_hyper_connection.register_forward_hook(capture_split),
        layer.self_attn.register_forward_hook(capture_write),
        layer.mlp_hyper_connection.register_forward_pre_hook(splice),
    ]
    try:
        z = rt.st.forward(layer, run, h)
        check(parts.get("applied"), "missing splice")
        return z
    finally:
        for hook in hooks:
            hook.remove()


def program(i, z, log):
    if i < 38:
        return old.program(i, z, log)
    if i == 38:
        d = dict(zip(p.MIDDLE, z.chunk(len(p.MIDDLE)), strict=True))
        d["last"] = rt.replace(d["base"], d["via"], old.S)
        d["cut"] = rt.replace(d["via"], d["base"], old.S)
        rt.rotated(d, log, "last", "base", old.S)
        rt.rotated(d, log, "cut", "via", old.S)
        d["reset"] = rt.replace(d["last"], d["base"], old.S)
        d["open"] = rt.replace(d["cut"], d["via"], old.S)
        for key, src in p.ORIGIN.items():
            d[key] = d[src]
    else:
        d = chunks(z)
        check(set(log["branches"]) == {"last", "cut"}, "missing branches")
    for k in p.ARMS[len(p.MIDDLE) + 2 :]:
        src = p.ORIGIN.get(k, "base" if k.startswith("last") else "via")
        check(torch.equal(d[k][:, :-1], d[src][:, :-1]), "last edit leaked")
    old.prev.verify_history(d)
    return p.ARMS, d, old.SAME


if __name__ == "__main__":
    rt.run(p, program, final_forward=final_forward)
