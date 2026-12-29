"""Singleton grid trials with an independent grouped arithmetic reference."""

import argparse
import json
import time
from pathlib import Path

import torch

from experiments.cale import (
    bank_plan,
    bank_probe,
    full,
    lab_plan,
    preflight,
    relay_runtime,
)
from experiments.cale import bank_transfer as p
from experiments.cale import lab_stream as st
from experiments.cale.bank_kernel import fixed
from experiments.cale.causal_stats import check
from experiments.cale.hinge_gpu import context

N = bank_plan.N


def start_case(lm, ids, block, phase):
    meta = {str(j): bank_probe.batch(lm, ids[16 * block + j]) for j in p.ROWS}
    states = {k: v["states"]["native"] for k, v in meta.items()}
    for k, b in meta.items():
        b["states"] = (
            dict.fromkeys(("native", "swap", "back"), states[k])
            if phase == "base" and k in ("0", "1")
            else {}
        )
    for a, b, n in p.PREFIXES:
        check(torch.equal(states[str(a)][:, :n], states[str(b)][:, :n]), "embedding")
    return states, meta, [], {}


def grouped(layer, meta):
    runs = {str(j): bank_probe.apply(layer, meta[str(j)], "native") for j in (0, 1)}
    counts = [torch.bincount(r[1][N:].flatten(), minlength=256) for r in runs.values()]
    comparisons = [(runs["0"], runs["1"])]
    for j in (0, 1):
        for mode in ("swap", "back"):
            candidate = bank_probe.apply(
                layer, meta[str(j)], mode, counts[j], counts[1 - j]
            )
            comparisons.append((candidate, runs[str(j ^ (mode == "swap"))]))
    return torch.stack(
        [
            (x[:N] != y[:N]).any()
            for a, b in comparisons
            for x, y in zip(a, b, strict=True)
        ]
    )


def step(layer, i, item, branch):
    states, meta, trace, log = item
    ref = grouped(layer, meta) if branch is None else None
    hook = layer.mlp.experts.register_forward_hook(fixed)
    try:
        for k, h in states.items():
            states[k] = st.forward(layer, context(meta, k), h).cpu()
    finally:
        hook.remove()
    flags = [
        not torch.equal(states[str(a)][:, :n], states[str(b)][:, :n])
        for a, b, n in p.PREFIXES
    ]
    trace.append((flags, ref))
    if branch and i in (23, 24):
        branch(states, i, log)


def end_case(lm, head, item, branch):
    states, meta, trace, log = item
    record = {
        "prefix": [
            sum(int(m[0][j]) << i for i, m in enumerate(trace))
            for j in range(len(p.PREFIXES))
        ],
        "scores": {
            k: st.decode(lm, head, h.cuda(), context(meta, k))[0]
            for k, h in states.items()
        },
    }
    if branch:
        record["checks"] = log
    else:
        flags = torch.stack([m[1] for m in trace]).long()
        record["masks"] = (
            (flags * (1 << torch.arange(40, device="cuda")).unsqueeze(1))
            .sum(0)
            .view(5, 5)
            .tolist()
        )
        record["grouped"] = {
            j + "." + m: [
                st.decode(
                    lm,
                    head,
                    h.cuda(),
                    {**meta[j], "last": torch.tensor([pos], device="cuda")},
                )[0]
                for pos in (N - 1, 93)
            ]
            for j in ("0", "1")
            for m, h in meta[j]["states"].items()
        }
    return record


@torch.inference_mode()
def run(folder, packed, source, seed, job, phase):
    t = time.monotonic()
    dest = folder / f"{phase}-{job}.json"
    check(folder.name == p.SEEDS[seed] and not dest.exists(), "destination")
    diagnostic = preflight.read(p.ROOT / "bank-audit.json")
    check(
        lab_plan.digest(diagnostic) == p.PROBE and diagnostic["decision"]["eligible"],
        "grid not eligible",
    )
    branch = None
    if phase == "edit":
        from experiments.cale.bank_paths import authorize, expand

        authorize(folder.parent)
        branch = expand
    lm, head, tok = st.load_trunk(packed)
    ids, contract = p.tokens(seed, tok)
    check(contract == p.inputs()[str(seed)], "changed input")
    blocks = list(range(job, 48, 3))
    cases = [start_case(lm, ids, k, phase) for k in blocks]
    ix = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    check(len(lm.layers) == 40, "layer count")
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, ix, i)
        for item in cases:
            step(layer, i, item, branch)
        st.release(layer)
        st.progress(i, t)
    results = [end_case(lm, head, item, branch) for item in cases]
    if branch:
        ref = preflight.read(folder / f"base-{job}.json")
        for r, base in zip(results, ref["results"], strict=True):
            z = r["scores"]
            check(
                r["prefix"] == base["prefix"]
                and all(z[k] == v for k, v in base["scores"].items()),
                "base replay",
            )
            check(z["suffix"] == z["1"] and z["neutral"] == z["2"], "suffix")
            for prefix, key in (("", "lu"), ("d.", "delta")):
                check(
                    z[prefix + "u.rescue"] == z[key]
                    and z[prefix + "u.revert"] == z["l"],
                    "restoration",
                )
    obj = {
        "job": job,
        "seed": seed,
        "phase": phase,
        "contract": lab_plan.digest(contract),
        "blocks": blocks,
        "results": results,
    }
    full.atomic(dest, json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n")
    print(phase, seed, job, "complete", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "packed", "source"):
        cli.add_argument(key, type=Path)
    cli.add_argument("seed", type=int, choices=tuple(p.SEEDS))
    cli.add_argument("job", type=int, choices=range(3))
    cli.add_argument("phase", choices=("base", "edit"))
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        run(**vars(cli.parse_args()))
