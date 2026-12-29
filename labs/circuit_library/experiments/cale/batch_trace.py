"""Trace the same BD target through individual routed operations at layer zero."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.cale import companions_gpu as batches
from experiments.cale import companions_plan as c
from experiments.cale import drift_plan as plan
from experiments.cale import lab_plan, preflight, relay_runtime
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check

LENGTH = 95
STAGES = plan.STAGES


def execute(layer, b, override=None):
    """Patch only the target's routed output. Other tokens and shared experts stay live."""
    cache = []

    def capture(_, args, res):
        x, index, weights = args[:3]
        check(len(x) == len(res) == 8 * LENGTH, "expected eight full sentences")
        cache.append((x, index, weights, res))
        if override is not None:
            patched = res.clone()
            patches = override(args) if callable(override) else [override]
            for part in patches:
                check(part.shape == patched[:LENGTH].shape, "patch shape")
                patched[:LENGTH] = part
            return patched

    hook = layer.mlp.experts.register_forward_hook(capture)
    try:
        h = st.forward(layer, b, b["h"])
    finally:
        hook.remove()
    check(len(cache) == 1, "expert calls")
    return h, cache[0]


def project(rows, weights, labels, offsets, mode):
    from transformers.integrations.moe import _grouped_linear

    if mode == "row":
        hits = labels.tolist()
        return torch.cat(
            [F.linear(rows[i : i + 1], weights[e]) for i, e in enumerate(hits)]
        )
    return _grouped_linear(rows, weights, offsets)


def trace(ex, args, mode="native", fixed_product=None):
    """Return target rows in pre-sort top-k order, never a comparison by packed offset."""
    from transformers.integrations.moe import _weighted_sum

    x, index, weights, original = args
    k = index.shape[1]
    if mode == "row":
        x, index, weights = (v[:LENGTH] for v in args[:3])
    labels, perm = index.flatten().sort()
    ends = torch.histc(labels.int(), bins=256, min=0, max=255).cumsum(
        0, dtype=torch.int32
    )
    n = k * LENGTH
    at = torch.empty_like(perm)
    at[perm] = torch.arange(len(perm), device=perm.device)
    ix = at[:n]
    if mode == "first":
        # Preserve expert loads and offsets. Pack target routes first in token order.
        ix = torch.argsort(torch.argsort(index[:LENGTH].flatten(), stable=True))
        hits = torch.bincount(index[:LENGTH].flatten(), minlength=256)
        extra = ends.long() - hits.cumsum(0)
        ix = ix + F.pad(extra, (1, 0))[index[:LENGTH].flatten()]
        check(torch.equal(labels[ix], index[:LENGTH].flatten()), "wrong expert")
    data = x[perm // k]
    if mode in ("first", "zero"):
        data.zero_()
        data[ix] = x[:LENGTH].repeat_interleave(k, 0)
    g, u = project(data, ex.gu, labels, ends, mode).chunk(2, -1)
    s = F.silu(g)
    z = s * u
    if fixed_product is not None:
        z[ix] = fixed_product
    y = project(z, ex.down, labels, ends, mode)[ix]
    w = weights[:LENGTH]
    weighted = y * w.reshape(-1, 1)
    out = _weighted_sum(y.view(*w.shape, -1), w).to(x.dtype)
    if mode == "native" and fixed_product is None:
        check(torch.equal(out, original[:LENGTH]), "trace replay")
    return dict(
        zip(STAGES, (g[ix], u[ix], s[ix], z[ix], y, weighted, out), strict=True)
    )


def delta(a, b):
    check(a.shape == b.shape, "incompatible tensors")
    diff = (a.float() - b.float()).abs()
    return torch.stack([(diff > 0).sum(), (diff.amax(-1) > 0).sum(), diff.max()])


def routed(a, b):
    check(
        all(
            torch.equal(x[:LENGTH], y[:LENGTH])
            for x, y in zip(a[:3], b[:3], strict=True)
        ),
        "target inputs, expert order or weights differ",
    )
    ids = a[1][:LENGTH].flatten()
    counts = [torch.bincount(v[1].flatten(), minlength=256) for v in (a, b)]
    return (counts[0] != counts[1])[ids]


def diagnosis(ex, a, b, by_row=False):
    moved = routed(a, b)
    left, right = trace(ex, a), trace(ex, b)
    probes = {name: delta(left[name], right[name]) for name in STAGES}
    for side, src, ref in (("a", a, left), ("b", b, right)):
        zero = trace(ex, src, "zero")
        for key in STAGES:
            probes[side + ".zero." + key] = delta(zero[key], ref[key])
        fixed = trace(ex, src, "first")
        probes[side + ".first"] = delta(fixed["out"], ref["out"])
    first_a, first_b = trace(ex, a, "first"), trace(ex, b, "first")
    for key in STAGES:
        probes["first." + key] = delta(first_a[key], first_b[key])
    for key in ("gate", "up", "product", "down"):
        anydiff = (left[key] != right[key]).any(-1)
        probes["load." + key] = torch.stack(
            [moved.sum(), (anydiff & moved).sum(), (anydiff & ~moved).sum()]
        )
    for side, src, ref in (("a", a, right), ("b", b, left)):
        down = trace(ex, src, fixed_product=ref["product"])
        for key in ("down", "out"):
            probes[side + ".fixed." + key] = delta(down[key], ref[key])
    if by_row:
        backend = torch.backends.cuda.matmul
        before = backend.allow_bf16_reduced_precision_reduction
        check(before, "expected default BF16 reduction policy")
        try:
            backend.allow_bf16_reduced_precision_reduction = False
            strict_a, strict_b = trace(ex, a, "zero"), trace(ex, b, "zero")
        finally:
            backend.allow_bf16_reduced_precision_reduction = before
        row = trace(ex, a, "row")
        row_b = trace(ex, b, "row")
        for key in STAGES:
            probes["strict." + key] = delta(strict_a[key], strict_b[key])
            probes["a.strict." + key] = delta(strict_a[key], left[key])
            probes["b.strict." + key] = delta(strict_b[key], right[key])
            probes["row." + key] = delta(row[key], row_b[key])
            for side, ref in (("a", left), ("b", right)):
                probes[side + ".row." + key] = delta(row[key], ref[key])
    numbers = torch.stack(list(probes.values())).tolist()
    return {
        key: [int(x), int(y), z] for key, (x, y, z) in zip(probes, numbers, strict=True)
    }


def source_data(folder, job, tok):
    seed = c.p.verify(folder)
    base = preflight.read(folder / f"plain-{job}.json")
    parent = preflight.read(folder / f"companions-{job}.json")
    rows, ids, info = c.p.batch_inputs(seed, tok)
    check(info == base["input"] and lab_plan.digest(info) == c.p.INPUTS[seed], "input")
    meta = c.contract(rows, base, job)
    check(all(parent[k] == v for k, v in meta.items()), "parent")
    return parent, rows, ids


@torch.inference_mode()
def pilot(folder, packed, source):
    from transformers.integrations.moe import _can_use_grouped_mm

    lm, _, tok = st.load_trunk(packed)
    _, rows, ids = source_data(folder, 0, tok)
    layout = c.layouts(rows, 0)
    ix = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    layer = lm.layers[0]
    layer.mlp.experts = ex = st.raw_experts(source, ix, 0)
    for x in "03":
        a, b = [execute(layer, batches.make(lm, ids, layout[x + y])) for y in "03"]
        print(
            "grouped",
            _can_use_grouped_mm(a[1][0], ex.gu.transpose(1, 2), a[1][1]),
            torch.__version__,
        )
        print(x, json.dumps(diagnosis(ex, a[1], b[1], True)), flush=True)
    st.release(layer)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "packed", "source"):
        cli.add_argument(key, type=Path)
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        pilot(**vars(cli.parse_args()))
