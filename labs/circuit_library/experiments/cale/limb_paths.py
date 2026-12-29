"""Block 24 interventions on realized residual writes and later attention outputs."""

import torch

from experiments.cale import atlas_paths as atlas
from experiments.cale import lab_plan, limb_data, preflight
from experiments.cale import lab_stream as st
from experiments.cale import limb_ops as op
from experiments.cale import limb_plan as p
from experiments.cale.causal_stats import check
from experiments.cale.span_gpu import controls

U = op.U


def authorize(root):
    gate = preflight.read(p.ROOT / "limb-native.json")
    check(
        gate["eligible"]
        and lab_plan.digest(gate)
        == "c4e24488c823aa6ecdae3deb147dc2a87f7a86db621aaffcba66736cfc408c8c",
        "native gate",
    )
    check(limb_data.load(root, "base")[1] == gate["hashes"], "changed results")


def ratio(x, y, other):
    before = x[:, U].double()
    return float(
        (other[:, U].double() - before).norm() / (y[:, U].double() - before).norm()
    )


def inputs(states, pair, vectors, logs):
    v = vectors[pair]
    alt = p.previous.WRONG[pair]
    w = vectors[alt] if alt in vectors else -vectors[alt[::-1]]
    w = w * (v.norm() / w.norm())
    out = {}
    for idx, key in ((0, ""), (2, "second.")):
        a, b = states[str(idx)], states[str(idx + 1)]
        x = atlas.hinge.replace(a, atlas.L, b)
        out[key + "l"] = x
        out[key + "plus"] = atlas.add(x, v)
        out[key + "alone"] = atlas.add(a, v)
    out["wrong"] = atlas.add(out["l"], w)
    out["minus"] = atlas.add(out["l"], -v)
    logs["wrong_input"] = ratio(out["l"], out["plus"], out["wrong"])
    return out


def move(x, y, site):
    step = y[:, U].double() - x[:, U].double()
    out = x.clone()
    out[:, site] = (x[:, site].double() + step).to(x.dtype)
    actual = out[:, site].double() - x[:, site].double()
    norm = actual.norm() * step.norm()
    return out, [
        float(actual.norm() / step.norm()),
        float((step * actual).sum() / norm.clamp_min(1e-30)),
    ]


def factorial(x, y, left, right, wrong, log):
    check(
        torch.equal(x, op.join(left)) and torch.equal(y, op.join(right)),
        "block endpoints",
    )
    check(torch.equal(x[:, :U], y[:, :U]), "earlier outputs")
    sub = tuple(tuple(v[:, U : U + 1] for v in parts) for parts in (left, right))
    out = {}
    for mask in range(32):
        section = op.join(op.select(*sub, mask))
        for tag, background in (("u", x), ("t", y)):
            if tag == "t" and mask not in p.CUTS:
                continue
            value = background.clone()
            value[:, U : U + 1] = section
            out[tag + str(mask)] = value
    check(torch.equal(out["u0"], x) and torch.equal(out["t31"], y), "source replay")
    # Use the wrong residual only. Keep all four other realized terms on L.
    d = x.clone()
    d[:, U : U + 1] = op.join((wrong[:, U : U + 1], *sub[0][1:]))
    out["pass.wrong"] = d
    log["wrong_output"] = ratio(x, out["u1"], d)
    for k, base, value, old in (("pass", x, out["u1"], 0), ("cut", y, out["t30"], 31)):
        actual, r0, r1 = controls(base, value, [U], log, k)
        check(torch.equal(actual, value), "residual location")
        out[k + ".rot0"], out[k + ".rot1"] = r0, r1
        for site, pos in (("v", 62), ("w", 69)):
            name = k + "." + site
            out[name], log[name] = move(base, value, pos)
        # Flip only R back in the same operand tuple.
        altered = op.select(*sub, old ^ 1)
        restored = op.select(altered, sub[int(old == 31)], 1)
        undo = value.clone()
        undo[:, U : U + 1] = op.join(restored)
        check(torch.equal(undo, base), "undo residual")
        out[k + ".undo"] = undo
    return out


def suffix(layer, meta, h, donor, undo):
    calls = []

    def swap(module, args, out):
        calls.append(1)
        trial = out.clone()
        trial[:, U + 1 :] = donor[:, U + 1 :]
        if undo:
            trial[:, U + 1 :] = out[:, U + 1 :]
        return trial

    handle = layer.linear_attn.register_forward_hook(swap)
    try:
        z = st.forward(layer, meta, h)
    finally:
        handle.remove()
    check(len(calls) == 1, "suffix call")
    return z


def intervene(layer, meta, l, plus, wrong, logs):
    x, left = op.capture(layer, meta, l.cuda())
    y, right = op.capture(layer, meta, plus.cuda())
    logs["changed"] = op.diagnostic(left, right)
    z = factorial(x, y, left, right, wrong.cuda(), logs)
    z["l"], z["plus"] = x, y
    for name, source, donor, undo, key in (
        ("on", l, right, False, "t0"),
        ("off", plus, left, False, "u31"),
        ("reset", l, right, True, "l"),
        ("rescue", plus, left, True, "plus"),
    ):
        state = suffix(layer, meta, source, donor[1], undo)
        check(torch.equal(state, z[key]), "suffix reconstruction " + name)
        z["late." + name] = state
    return {k: v.cpu() for k, v in z.items()}
