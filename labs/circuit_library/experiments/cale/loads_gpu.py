"""Fresh independent count-only swaps. Both 94 and 95 token templates, no fitted weights."""

import argparse
import json
import time
from pathlib import Path

import torch

from experiments.cale import full, lab_plan, preflight, relay_runtime
from experiments.cale import lab_stream as st
from experiments.cale import loads_plan as p
from experiments.cale.causal_stats import check


def alternate(ex, args, n, counts):
    x, idx, w = args[:3]
    if counts is None:
        return ex.forward(x[:n], idx[:n], w[:n])
    # Build a new tensor from the target and the counts, using no other input features.
    fake = (
        torch.arange(256, dtype=idx.dtype, device=idx.device)
        .repeat_interleave(counts, output_size=idx[n:].numel())
        .view_as(idx[n:])
    )
    ix = torch.cat([idx[:n], fake])
    data = torch.cat([x[:n], torch.zeros_like(x[n:])])
    coeff = torch.cat([w[:n], torch.zeros_like(w[n:])])
    return ex.forward(data, ix, coeff)[:n]


def evaluate(layer, b, mode, no, own=None, peer=None):
    n = b["x"].shape[1]
    cache = []

    def patch(ex, args, raw):
        check(len(raw) == 8 * n, "eight rows")
        if mode == "native":
            hist = torch.bincount(args[1][n:].flatten(), minlength=256)
            cache.append((hist, raw[:n].clone()))
            return None
        out = raw.clone()
        if mode == "zero":
            out[:n] = peer[1]
        elif mode == "alone":
            out[:n] = alternate(ex, args, n, None)
        else:
            check(mode in ("all", "back"), "unregistered arm")
            out[:n] = alternate(ex, args, n, peer[0])
            if mode == "back":
                out[:n] = alternate(ex, args, n, own[0])
        return out

    if mode == "zero" and no:
        return st.forward(layer, b, b["states"][mode]), None
    h = layer.mlp.experts.register_forward_hook(patch)
    try:
        v = st.forward(layer, b, b["states"][mode])
    finally:
        h.remove()
    return v, cache[0] if mode == "native" else None


def batch(lm, ids, ix):
    x = torch.tensor([ids[i] for i in ix], device="cuda")
    check(len(x) == 8 and x.size(1) in (94, 95), "batch shape")
    h, kw = st.prepare(lm, x)
    return {
        "x": x,
        "ids": list(range(8)),
        "last": torch.full((8,), x.size(1) - 1, dtype=torch.long, device=x.device),
        "kw": kw,
        "states": dict.fromkeys(p.MODES, h),
    }


def step(layer, pair, i):
    native = [evaluate(layer, b, "native", i) for b in pair]
    values = []
    for k, b in enumerate(pair):
        current = {"native": native[k][0]}
        for mode in p.MODES[1:]:
            value, _ = evaluate(layer, b, mode, i, native[k][1], native[1 - k][1])
            if not i:
                check(
                    torch.equal(value[1:], current["native"][1:]),
                    "unexpected peer edit",
                )
            current[mode] = value
        values.append(current)
    diffs = []
    for k, b in enumerate(pair):
        for mode, v in values[k].items():
            diffs.extend(
                (v[0] != ref[0]).any()
                for ref in (native[k][0], native[1 - k][0], values[1 - k][mode])
            )
            b["states"][mode] = v.cpu()
    return torch.stack(diffs).view(2, len(p.MODES), 3), (
        native[0][1][0] - native[1][1][0]
    ).abs().sum()


def finish(lm, head, pair, trace):
    masks = (
        (
            torch.stack([v[0] for v in trace]).long()
            * (1 << torch.arange(40, device="cuda")).view(40, 1, 1, 1)
        )
        .sum(0)
        .tolist()
    )
    return {
        "scores": [
            {m: st.decode(lm, head, b["states"][m].cuda(), b)[0] for m in p.MODES}
            for b in pair
        ],
        "different": [dict(zip(p.MODES, v, strict=True)) for v in masks],
        "loads": torch.stack([v[1] for v in trace]).tolist(),
    }


@torch.inference_mode()
def run(folder, packed, source, seed, job):
    start = time.monotonic()
    dest = folder / f"loads-{job}.json"
    check(folder.name == p.SEEDS[seed] and not dest.exists(), "destination")
    lm, head, tok = st.load_trunk(packed)
    ids, contract = p.tokens(seed, tok)
    check(contract == p.inputs()[str(seed)], "changed input")
    blocks = list(range(job, 48, 3))
    items = [
        {x: [batch(lm, ids, ix) for ix in p.layouts(seed, k, x)] for x in p.forms(seed)}
        for k in blocks
    ]
    traces = [{x: [] for x in p.forms(seed)} for _ in blocks]
    ix = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    check(len(lm.layers) == 40, "layer count")
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, ix, i)
        for case, history in zip(items, traces, strict=True):
            for x, pair in case.items():
                history[x].append(step(layer, pair, i))
        st.release(layer)
        st.progress(i, start)
    result = [
        {x: finish(lm, head, pair, h[x]) for x, pair in case.items()}
        for case, h in zip(items, traces, strict=True)
    ]
    record = {
        "seed": seed,
        "job": job,
        "blocks": blocks,
        "source": lab_plan.digest(contract),
        "results": result,
    }
    full.atomic(dest, json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
    print("loads", seed, job, "complete", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "packed", "source"):
        cli.add_argument(key, type=Path)
    cli.add_argument("seed", type=int, choices=tuple(p.SEEDS))
    cli.add_argument("job", type=int, choices=range(3))
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        run(**vars(cli.parse_args()))
