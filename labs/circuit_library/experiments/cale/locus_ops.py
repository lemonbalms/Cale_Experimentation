"""Intervene inside V and at o_proj on the very same pre-projection inputs."""

from contextlib import contextmanager

import torch

from experiments.cale import duet_head, duet_ops, readmap_gpu
from experiments.cale import locus_plan as p
from experiments.cale.causal_stats import check

SUFFIX = range(p.U + 1, 94)


def splice(raw, changed, which):
    check(
        raw.shape[:2] == (1, 94)
        and raw.shape == changed.shape
        and raw.dtype == changed.dtype,
        "projection shape",
    )
    if which == "swap_all":
        return changed.clone()
    if which == "undo_all":
        return raw.clone()
    pos, only = p.POSITIONS[which]
    x, y = (raw, changed) if only else (changed, raw)
    result = x.clone()
    result[:, pos] = y[:, pos]
    return result


@contextmanager
def variant(layer, copies, tag):
    if copies is None or tag == "clean":
        yield
        return
    if tag == "restore" or tag.endswith(".all"):
        with readmap_gpu.override(layer, copies[tag.split(".")[0]]):
            yield
        return
    kind, location = ("erase", tag) if "." not in tag else tag.split(".")
    original = layer.self_attn.v_proj
    altered = copies[kind]
    reverse = location == "undo_all"
    base, alternate = (altered, original) if reverse else (original, altered)
    count = 0

    def hook(_, args, z):
        nonlocal count
        count += 1
        alt = alternate(*args)
        raw, changed = (alt, z) if reverse else (z, alt)
        return splice(raw, changed, location)

    with readmap_gpu.override(layer, base):
        handle = base.register_forward_hook(hook)
        try:
            yield
        finally:
            handle.remove()
    check(count == len(p.readmap.CONDITIONS), "V call count")


def rotate(d):
    pairs = d.reshape(*d.shape[:-1], -1, 2)
    return torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).reshape_as(d)


def components(outputs):
    a, k, v, b = (outputs[c][:, p.U + 1 :].double() for c in "0kvb")
    check(
        a.shape[:2] == (1, 38) and a.shape == k.shape == v.shape == b.shape,
        "key suffix",
    )
    main = k - a
    interaction = (b - v) - main
    full = main + interaction
    undo = v + full - main - interaction
    check(torch.equal(v + full, b) and torch.equal(undo, v), "component identity")
    values = {}
    diagnostics = {}

    def realize(delta):
        output = outputs["v"].clone()
        output[:, p.U + 1 :] = v + delta
        return output, output[:, p.U + 1 :].double() - v

    values["undo"] = realize(undo - v)[0]
    for name, d in zip(p.COMPONENTS, (full, main, interaction), strict=True):
        values[name], actual = realize(d)
        norm = actual.norm()
        check(float(norm) > 0, "vanishing component")
        controls = []
        for sign, suffix in ((1, "+"), (-1, "-")):
            values[name + suffix], control = realize(sign * rotate(d))
            size = control.norm()
            ratio = float(size / norm)
            cosine = float((control * actual).sum() / (size * norm))
            check(abs(ratio - 1) < 0.02 and abs(cosine) < 0.02, "rotated projection")
            controls.append([ratio, cosine])
        diagnostics[name] = {"magnitude": float(norm), "controls": controls}
    return values, diagnostics


def projections(layer, meta, h, donor, anchor, original, branch):
    # Recompute the donor on this branch, changing U only.
    normal, a = duet_head.run_layer(layer, meta, h)
    other, b = duet_head.run_layer(layer, meta, duet_ops.splice(h, donor))
    check(torch.equal(normal[:, : p.U + 1], original[:, : p.U + 1]), "receiver prefix")
    check(torch.equal(h[:, : p.U + 1], anchor[:, : p.U + 1]), "incoming receiver")
    check(all(not torch.equal(a[q], b[q]) for q in ("k", "v")), "missing donor")
    result = {}
    outputs = {"0": a["o"]}
    for key in "kvb" if branch else "b":
        x, raw = duet_head.run_layer(layer, meta, h, b, key)
        check(all(torch.equal(raw[q], a[q]) for q in ("k", "v")), "incoming drift")
        outputs[key] = raw["o"]
        result[key] = duet_ops.splice(x, normal)
    check(
        torch.equal(result["b"][:, p.U + 1 :], other[:, p.U + 1 :])
        and torch.equal(outputs["b"][:, p.U + 1 :], b["o"][:, p.U + 1 :]),
        "donor equivalence",
    )
    if not branch:
        return result["b"]
    values, info = components(outputs)
    states = {"value": result["v"], "both": result["b"]}
    for key, source in values.items():
        x, raw = duet_head.run_layer(layer, meta, h, replace=(SUFFIX, source))
        check(torch.equal(raw["o"], outputs["0"]), "inlet mismatch")
        states[key] = duet_ops.splice(x, normal)
    return states, info
