"""Three-layer intervention with real controls injected before key/value normalization."""

import torch

from experiments.cale import (
    duet_head,
    duet_ops,
    duet_paths,
    lab_plan,
    preflight,
    trio_attention,
)
from experiments.cale import lab_stream as st
from experiments.cale import trio_data as data
from experiments.cale import trio_plan as p
from experiments.cale.causal_stats import check


def authorize(root):
    gate = preflight.read(p.ROOT / "trio-native.json")
    check(
        gate["eligible"]
        and lab_plan.digest(gate)
        == "35c4a2ca66b58e0e955923f3e9e9aaaa7d69b201d01b4869e8f302da5558a232",
        "eligibility",
    )
    check(data.load(root, "base")[1] == gate["hashes"], "original drift")


def branch(anchors, info, paths, projections):
    x, y = anchors["0"], anchors["1"]
    return duet_ops.Routes(x, y, paths), trio_attention.Transfers(
        x, y, info, projections, p.INDEXED
    )


def create(layer, states, info, pair, vectors, log):
    first, other, wrong = duet_paths.create(layer, states, info, pair, vectors, log)
    return [
        branch(first.anchors, info["0"], p.PRIMARY, p.PROJECTIONS),
        branch(other.anchors, info["2"], p.SECOND, p.CORE),
        wrong,
    ]


def variants(raw, donor, wrong):
    """Apply the identical displacement length to three competing directions."""
    a = raw.double()
    delta = donor.double() - a
    w = wrong.double() - a
    n = delta.norm()
    check(
        a.ndim == 2 and a.shape[0] == 1 and float(n) > 0 and float(w.norm()) > 0,
        "control signal",
    )
    offsets = [delta.roll(a.shape[-1] // d, dims=-1) for d in (3, 5)]
    offsets.append(w * (n / w.norm()))
    values = (a + torch.cat(offsets, dim=0)).to(raw.dtype)
    step = values.double() - a
    lengths = step.norm(dim=1)
    cos = (step * delta).sum(1) / (lengths * n)
    return values.split(1, dim=0), {
        "length": float(n),
        "ratio": (lengths / n).tolist(),
        "cos": cos.tolist(),
    }


def controls(i, mode, raw, donor, wrong, log):
    out = {}
    for tag, symbols in (("v", "acw"), ("k", "ACW")):
        edits, entry = variants(raw[tag], donor[tag], wrong[tag])
        log[f"{mode}.{i}.{tag}"] = entry
        for symbol, v in zip(symbols, edits, strict=True):
            out[symbol] = ({tag: v}, tag)
    return out


def advance(branches, layer, i, info, log):
    (routes, proj), (other, contrast), w = branches
    extra = None
    fn = None
    if i in p.TARGET:
        extra = duet_paths.controls_at(
            i, routes.anchors["0"], routes.anchors["1"], w, log
        )
    if i in (27, 31):
        new, wrong = duet_head.run_layer(layer, info["0"], w)

        def fn(site, mode, raw, donor):
            return controls(site, mode, raw, donor, wrong, log)

        branches[2] = new
    elif i < max(p.TARGET):
        branches[2] = st.forward(layer, info["0"], w).cpu()
    else:
        branches[2] = None
    routes.advance(i, lambda z: st.forward(layer, info["0"], z).cpu(), extra)
    other.advance(i, lambda z: st.forward(layer, info["2"], z).cpu())
    proj.advance(i, layer, fn)
    contrast.advance(i, layer)
    for a, b in ((routes, proj), (other, contrast)):
        for k, m in (("0", "pass"), ("1", "cut")):
            check(
                torch.equal(a.anchors[k], b.states[m]["0" * b.depth]),
                "receiver endpoint mismatch",
            )


def finish(branches):
    states = {}
    for prefix, (model, proj) in zip(("", "second."), branches[:2], strict=True):
        group = model.finish()
        for key, h in proj.finish().items():
            mode, tag = key.split(".")
            if tag in ("b", "bbb"):
                ref = group[mode + (".pair" if tag == "b" else ".triple")]
                check(torch.equal(h, ref), "joint projection/state identity")
            group[mode + ".proj." + tag] = h
        states.update({prefix + k: v for k, v in group.items()})
    return states
