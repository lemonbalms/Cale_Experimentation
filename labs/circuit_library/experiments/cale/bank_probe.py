"""Locate the earliest prefix divergence and intervene on suffix counts in both directions."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.cale import bank_plan as p
from experiments.cale import full, lab_plan, preflight, relay_runtime
from experiments.cale import lab_stream as st
from experiments.cale.bank_kernel import fixed
from experiments.cale.batch_trace import delta, project
from experiments.cale.causal_stats import check
from experiments.cale.loads_gpu import alternate

N = p.N


def projections(ex, args, mode):
    from transformers.integrations.moe import _weighted_sum

    x, idx, w, raw, _ = args
    ordered, perm = idx.flatten().sort()
    ends = torch.histc(ordered.int(), bins=256, min=0, max=255).cumsum(
        0, dtype=torch.int32
    )
    n = N * idx.size(-1)
    at = torch.empty_like(perm)
    at[perm] = torch.arange(len(perm), device=perm.device)
    ix = at[:n]
    rows = x[perm // idx.size(-1)]
    if mode == "zero":
        rows[perm // idx.size(-1) >= N] = 0
    if mode == "row":
        # Preserve the original token and route order; never evaluate a suffix row.
        ordered = idx[:N].flatten()
        rows = x[:N].repeat_interleave(idx.size(-1), 0)
        ix = slice(None)
    g, u = project(rows, ex.gu, ordered, ends, mode).chunk(2, -1)
    z = F.silu(g) * u
    y = project(z, ex.down, ordered, ends, mode)[ix]
    out = _weighted_sum(y.view(*w[:N].shape, -1), w[:N]).to(x.dtype)
    if mode == "native":
        check(torch.equal(out, raw[:N]), "projection replay")
    return {"gate": g[ix], "up": u[ix], "product": z[ix], "down": y, "expert": out}


def diagnose(ex, inputs, i):
    left, right = inputs
    same = all(
        torch.equal(a[:N], b[:N]) for a, b in zip(left[:3], right[:3], strict=True)
    )
    native = [projections(ex, r, "native") for r in inputs]
    counts = [torch.bincount(r[1][N:].flatten(), minlength=256) for r in inputs]
    log = {
        "layer": i,
        "equal_routes_and_inputs": same,
        "load_l1": int((counts[0] - counts[1]).abs().sum()),
    }

    def compare(a, b):
        return {k: delta(v, b[k]).tolist() for k, v in a.items()}

    log["native"] = compare(*native)
    log["zero"] = [
        compare(projections(ex, r, "zero"), ref)
        for r, ref in zip(inputs, native, strict=True)
    ]
    log["row"] = compare(*(projections(ex, r, "row") for r in inputs))
    return log


def batch(lm, ids):
    x = torch.tensor([ids], device="cuda")
    h, kw = st.prepare(lm, x)
    return {
        "x": x,
        "kw": kw,
        "ids": [0],
        "last": torch.tensor([93], device=x.device),
        "states": dict.fromkeys(p.MODES, h),
    }


def apply(layer, b, mode, own=None, other=None):
    snapshot = []

    def patch(ex, args, raw):
        out = raw
        if mode == "fixed":
            out = fixed(ex, args, raw)
        elif mode != "native":
            out = raw.clone()
            if mode in ("swap", "back"):
                out[:N] = alternate(ex, args, N, other)
            if mode in ("zero", "back", "split"):
                out[:N] = alternate(ex, args, N, None if mode == "split" else own)
        snapshot.append((*args[:3], out))
        return out

    hook = layer.mlp.experts.register_forward_hook(patch)
    try:
        h = st.forward(layer, b, b["states"][mode])
    finally:
        hook.remove()
    check(len(snapshot) == 1, "routed calls")
    b["states"][mode] = h.cpu()
    return (*snapshot[0], h[0])


def step(layer, pair, log, i):
    runs = [apply(layer, b, "native") for b in pair]
    counts = [torch.bincount(r[1][N:].flatten(), minlength=256) for r in runs]
    if log["first"] is None and not torch.equal(runs[0][-1][:N], runs[1][-1][:N]):
        log["first"] = diagnose(layer.mlp.experts, runs, i)
    states = {f"{j}.native": r for j, r in enumerate(runs)}
    for j, b in enumerate(pair):
        for mode in p.MODES[1:]:
            states[f"{j}.{mode}"] = apply(layer, b, mode, counts[j], counts[1 - j])
    flags = torch.stack(
        [
            (x[:N] != y[:N]).any()
            for a, b in p.PAIRS.values()
            for x, y in zip(states[a], states[b], strict=True)
        ]
    )
    return flags.reshape(len(p.PAIRS), len(p.FIELDS)), (
        counts[0] - counts[1]
    ).abs().sum()


def finish(lm, head, pair, trace, log):
    scores = {}
    for j, b in enumerate(pair):
        for mode, h in b["states"].items():
            scores[f"{j}.{mode}"] = [
                st.decode(
                    lm,
                    head,
                    h.cuda(),
                    {**b, "last": torch.tensor([pos], device="cuda")},
                )[0]
                for pos in (N - 1, 93)
            ]
    masks = (
        (
            torch.stack([m for m, _ in trace]).long()
            * (1 << torch.arange(40, device="cuda")).view(40, 1, 1)
        )
        .sum(0)
        .tolist()
    )
    log.update(
        scores=scores,
        loads=torch.stack([d for _, d in trace]).tolist(),
        masks={
            k: dict(zip(p.FIELDS, v, strict=True))
            for k, v in zip(p.PAIRS, masks, strict=True)
        },
    )
    return log


@torch.inference_mode()
def run(folder, packed, source, job):
    dest = folder / f"probe-{job}.json"
    check(folder.name == "bank-221" and not dest.exists(), "destination")
    t = time.monotonic()
    lm, head, tok = st.load_trunk(packed)
    ids, spec = p.old.tokens(p.SEED, tok)
    check(spec == p.old.inputs()[str(p.SEED)], "input")
    blocks = list(range(job, 24, 3))
    cases = [[batch(lm, ids[16 * k + j]) for j in (0, 1)] for k in blocks]
    for a, b in cases:
        check(
            torch.equal(a["states"]["native"][:, :N], b["states"]["native"][:, :N]),
            "embedding",
        )
    traces = [[] for _ in cases]
    logs = [{"first": None} for _ in cases]
    ix = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    check(len(lm.layers) == 40, "layers")
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, ix, i)
        for pair, trace, log in zip(cases, traces, logs, strict=True):
            trace.append(step(layer, pair, log, i))
        st.release(layer)
        st.progress(i, t)
    results = [
        finish(lm, head, *case) for case in zip(cases, traces, logs, strict=True)
    ]
    record = {
        "job": job,
        "blocks": blocks,
        "protocol": lab_plan.digest(p.RULES),
        "results": results,
    }
    full.atomic(dest, json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
    print("probe", p.SEED, job, "complete", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "packed", "source"):
        cli.add_argument(key, type=Path)
    cli.add_argument("job", type=int, choices=range(3))
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        run(**vars(cli.parse_args()))
