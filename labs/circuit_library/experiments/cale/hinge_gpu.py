"""Run fixed target-only batches, preserving the arithmetic mode through readout."""

import argparse
import json
import time
from pathlib import Path

import torch

from experiments.cale import full, lab_plan, preflight, relay_runtime
from experiments.cale import hinge_plan as p
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check


def isolate(ex, args, raw):
    x, idx, weights = args[:3]
    check(len(x) == len(raw) == 8 * 94, "routed batch")
    result = raw.clone()
    result[:94] = ex.forward(x[:94], idx[:94], weights[:94])
    return result


def initial(lm, ids, k, mode):
    states, meta = {}, {}
    for r in p.ROWS:
        x = torch.tensor([ids[i] for i in p.layout(k, r, mode)], device="cuda")
        h, kw = st.prepare(lm, x)
        states[str(r)] = h
        meta[str(r)] = {
            "x": x,
            "kw": kw,
            "ids": list(range(len(x))),
            "last": torch.full((len(x),), 93, dtype=torch.long, device=x.device),
        }
    return states, meta, {}


def context(meta, key):
    r = (
        key
        if key in meta
        else "1"
        if key.startswith("reverse.")
        else "4"
        if key.startswith("second.")
        else "0"
    )
    return meta[r]


def step(layer, item, mode, i, branch):
    states, meta, log = item
    hook = layer.mlp.experts.register_forward_hook(isolate) if mode == "split" else None
    try:
        for k, x in states.items():
            states[k] = st.forward(layer, context(meta, k), x).cpu()
    finally:
        if hook is not None:
            hook.remove()
    if branch and i in (23, 24):
        branch(states, mode, i, log)


def finish(lm, head, item):
    states, meta, log = item
    return {
        "scores": {
            k: st.decode(lm, head, x.cuda(), context(meta, k))[0]
            for k, x in states.items()
        },
        "checks": log,
    }


@torch.inference_mode()
def run(folder, packed, source, seed, job, phase):
    start = time.monotonic()
    dest = folder / f"{phase}-{job}.json"
    check(folder.name == p.SEEDS[seed] and not dest.exists(), "destination")
    branch = None
    if phase == "edit":
        from experiments.cale.hinge_edit import authorize, expand

        authorize(folder.parent)
        branch = expand
    lm, head, tok = st.load_trunk(packed)
    ids, contract = p.tokens(seed, tok)
    check(contract == p.inputs()[str(seed)], "changed input")
    blocks = list(range(job, 48, 3))
    cases = [{mode: initial(lm, ids, k, mode) for mode in p.MODES} for k in blocks]
    ix = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    check(len(lm.layers) == 40, "layer count")
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, ix, i)
        for case in cases:
            for mode, item in case.items():
                step(layer, item, mode, i, branch)
        st.release(layer)
        st.progress(i, start)
    results = [
        {m: finish(lm, head, item) for m, item in case.items()} for case in cases
    ]
    if branch:
        native = preflight.read(folder / f"base-{job}.json")
        for row, ref in zip(results, native["results"], strict=True):
            for m, x in row.items():
                z = x["scores"]
                check(
                    all(z[str(k)] == ref[m]["scores"][str(k)] for k in p.ROWS), "replay"
                )
                if m != "batch":
                    check(
                        z["u.rescue"] == z["lu"] and z["u.revert"] == z["l"],
                        "restoration",
                    )
    record = {
        "seed": seed,
        "job": job,
        "phase": phase,
        "blocks": blocks,
        "source": lab_plan.digest(contract),
        "results": results,
    }
    full.atomic(dest, json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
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
