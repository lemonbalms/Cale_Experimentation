"""Replace only the U value seen at selected entrances. Preserve the computed suffix."""

import torch

from experiments.cale import atlas_paths, lab_plan, preflight
from experiments.cale import duet_data as data
from experiments.cale import duet_ops as op
from experiments.cale import duet_plan as p
from experiments.cale import duet_probe as probe
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check
from experiments.cale.span_gpu import controls

U = op.U


def authorize(root):
    gate = preflight.read(p.ROOT / "duet-native.json")
    check(
        gate["eligible"]
        and lab_plan.digest(gate)
        == "261c8d15ae9667c53f1ec80c89b91c480046673df8c0a54aba50c40329bfd570",
        "eligibility",
    )
    check(data.load(root, "base")[1] == gate["hashes"], "original drift")


def create(layer, states, info, pair, vectors, log):
    l, plus = probe.labels(states, pair, vectors)
    x, y = op.endpoint(layer, info["0"], l, plus)
    other = p.old.previous.WRONG[pair]
    w = vectors[other] if other in vectors else -vectors[other[::-1]]
    alt = atlas_paths.add(l, w * (vectors[pair].norm() / w.norm()))
    x0, wrong = op.endpoint(layer, info["0"], l, alt)
    check(
        torch.equal(x, x0) and torch.equal(op.splice(x, wrong), wrong), "wrong endpoint"
    )
    src = {"0": states["2"], "1": states["3"]}
    a, b = op.endpoint(layer, info["2"], *probe.labels(src, pair, vectors))
    log["wrong_pair"] = other
    return [op.Routes(x, y, p.PRIMARY), op.Routes(a, b, p.SECOND), wrong]


def rescale(x, y, w):
    base = x[:, U].double()
    step = y[:, U].double() - base
    alt = w[:, U].double() - base
    target = step.norm()
    check(float(alt.norm()) > 0 and float(target) > 0, "zero length")
    out = x.clone()
    out[:, U] = (base + alt * (target / alt.norm())).to(x.dtype)
    actual = out[:, U].double() - base
    return out, [
        float(actual.norm() / target),
        float((actual * step).sum() / (target * actual.norm())),
    ]


def controls_at(i, x, y, wrong, log):
    extra = {}
    for tag, base, donor, keys in (("pass", x, y, "wab"), ("cut", y, x, "WAB")):
        key = f"{tag}.{i}"
        _, a, b = controls(base, donor, [U], log, key)
        w, log[key]["wrong"] = rescale(base, donor, wrong)
        extra.update(zip(keys, (w, a, b), strict=True))
    return extra


def advance(branches, layer, i, info, log):
    main, second, w = branches
    extra = (
        controls_at(i, main.anchors["0"], main.anchors["1"], w, log)
        if i in p.TARGET
        else None
    )
    if i < max(p.TARGET):
        branches[2] = st.forward(layer, info["0"], w).cpu()
    else:
        branches[2] = None
    main.advance(i, lambda z: st.forward(layer, info["0"], z).cpu(), extra)
    second.advance(i, lambda z: st.forward(layer, info["2"], z).cpu())


def finish(branches):
    main, second, _ = branches
    return main.finish() | {"second." + k: v for k, v in second.finish().items()}
