"""Cross only U, holding the real value transfer constant during key controls."""

import torch

from experiments.cale import duet_head, duet_ops, duet_paths, trio_attention, trio_paths
from experiments.cale import keypath_plan as p
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check


def create(layer, states, info, pair, vectors, log):
    first, second, wrong = duet_paths.create(layer, states, info, pair, vectors, log)

    def branch(model, meta, schedules, reads):
        x, y = model.anchors["0"], model.anchors["1"]
        return (
            duet_ops.Routes(x, y, schedules),
            trio_attention.Transfers(x, y, meta, reads, p.SITES),
        )

    return [
        branch(first, info["0"], p.grid.PATHS, p.READS),
        branch(second, info["2"], p.SECOND, p.ANCHORS),
        wrong,
    ]


def controls(raw, donor, wrong):
    keys, checks = trio_paths.variants(raw["k"], donor["k"], wrong["k"])
    edits = {
        symbol: ({"k": k, "v": donor["v"]}, "b")
        for symbol, k in zip(p.CONTROLS, keys, strict=True)
    }
    return edits, checks


def geometry(o):
    """Use the entire suffix, leaving the source and the common prefix out."""
    a, k, v, b = (o[t][:, duet_ops.U + 1 :].double() for t in "0kvb")
    check(
        a.shape[0:2] == (1, 38) and a.shape == k.shape == v.shape == b.shape, "suffix"
    )
    x, y = v - a, b - k
    u, w = k - a, b - v
    nx, ny = x.norm(), y.norm()
    return {
        "v0": float(nx),
        "v1": float(ny),
        "k0": float(u.norm()),
        "k1": float(w.norm()),
        "interaction": float((y - x).norm()),
        "v_cos": float((x * y).sum() / (nx * ny)) if float(nx * ny) > 0 else None,
    }


def local(layer, meta, anchor, raw, donor):
    out = {"0": raw["o"]}
    for role in "kvb":
        _, capture = duet_head.run_layer(layer, meta, anchor, donor, role)
        check(all(torch.equal(capture[k], raw[k]) for k in ("k", "v")), "local donor")
        out[role] = capture["o"]
    return geometry(out)


def advance(branches, layer, i, info, log):
    (model, proj), (second, contrast), wrong = branches
    fn = None
    if i in p.SITES:
        h, alt = duet_head.run_layer(layer, info["0"], wrong)

        def fn(site, mode, raw, donor):
            edits, diagnostics = controls(raw, donor, alt)
            anchor = model.anchors["0" if mode == "pass" else "1"]
            log[f"{mode}.{site}"] = {
                "directions": diagnostics,
                "response": local(layer, info["0"], anchor, raw, donor),
            }
            return edits

        branches[2] = h
    elif i < max(p.SITES):
        branches[2] = st.forward(layer, info["0"], wrong).cpu()
    else:
        branches[2] = None
    proj.advance(i, layer, fn)
    contrast.advance(i, layer)
    duet_ops.advance(layer, i, (model, info["0"]))
    duet_ops.advance(layer, i, (second, info["2"]))
    for a, b in ((model, proj), (second, contrast)):
        for bit, m in (("0", "pass"), ("1", "cut")):
            check(
                torch.equal(a.anchors[bit], b.states[m]["0" * b.depth]),
                "receiver drift",
            )


def finish(branches):
    states = {}
    for prefix, (model, proj) in zip(("", "second."), branches[:2], strict=True):
        group = model.finish()
        for key, h in proj.finish().items():
            mode, tag = key.split(".")
            if tag == "bbb":
                ref = group[
                    mode
                    + (
                        ".triple"
                        if prefix
                        else ".11.35"
                        if mode == "pass"
                        else ".00.35"
                    )
                ]
                check(torch.equal(h, ref), "whole trajectory")
            group[mode + ".read." + tag] = h
        states.update({prefix + k: h for k, h in group.items()})
    return states
