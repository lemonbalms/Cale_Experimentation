"""Singleton decoder runs for 228/229. Keep every native row live in all phases."""

import argparse
import json
import time
from pathlib import Path

import torch

from experiments.cale import (
    atlas_calib,
    bank_probe,
    full,
    lab_plan,
    preflight,
    relay_runtime,
)
from experiments.cale import lab_stream as st
from experiments.cale import limb_plan as p
from experiments.cale.bank_kernel import fixed
from experiments.cale.causal_stats import check


def initial(lm, ids, k):
    meta = {j: bank_probe.batch(lm, ids[4 * k + int(j)]) for j in p.INPUTS}
    states = {j: b["states"]["native"] for j, b in meta.items()}
    for b in meta.values():
        b["states"].clear()
    return states, meta, [0] * len(p.PREFIXES), {}


def context(meta, key):
    return meta[key] if key in meta else meta["2" if key.startswith("second.") else "0"]


def step(layer, i, case, pair, vectors, edit):
    states, meta, prefix, logs = case
    if i == 24 and edit:
        from experiments.cale.limb_paths import intervene

        changed = intervene(
            layer, meta["0"], states["l"], states["plus"], states["wrong"], logs
        )
    else:
        changed = {}
    for key, x in states.items():
        if key not in changed:
            states[key] = st.forward(layer, context(meta, key), x).cpu()
    states.update(changed)
    for j, (a, b, n) in enumerate(p.PREFIXES):
        if not torch.equal(states[str(a)][:, :n], states[str(b)][:, :n]):
            prefix[j] |= 1 << i
    if i == 23 and edit:
        from experiments.cale.limb_paths import inputs

        states.update(inputs(states, pair, vectors, logs))


@torch.inference_mode()
def run(folder, packed, source, seed, job, phase):
    t = time.monotonic()
    dest = folder / f"{phase}-{job}.json"
    check(folder.name == p.SEEDS[seed] and not dest.exists(), "destination")
    check(
        lab_plan.digest(preflight.read(p.ROOT / "limb-audit.json")) == p.PROBE, "probe"
    )
    vectors, _, meta = atlas_calib.inventory(folder.parent / "atlas-224")
    check(meta == p.previous.inputs()["calibration"], "calibration")
    edit = phase == "edit"
    if edit:
        from experiments.cale.limb_paths import authorize

        authorize(folder.parent)
    lm, head, tok = st.load_trunk(packed)
    ids, contract = p.tokens(seed, tok)
    check(contract == p.inputs()[str(seed)], "contract")
    blocks = list(range(job, 48, 3))
    cases = [initial(lm, ids, k) for k in blocks]
    ix = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    check(len(lm.layers) == 40, "depth")
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, ix, i)
        hook = layer.mlp.experts.register_forward_hook(fixed)
        try:
            for k, case in zip(blocks, cases, strict=True):
                step(layer, i, case, p.PAIRS[k % 6], vectors, edit)
        finally:
            hook.remove()
        st.release(layer)
        st.progress(i, t)
    results = []
    for states, info, prefix, logs in cases:
        check(set(states) == set(p.ARMS if edit else p.INPUTS), "keys")
        z = {
            key: st.decode(lm, head, v.cuda(), context(info, key))[0]
            for key, v in states.items()
        }
        results.append({"scores": z, "prefix": prefix, "checks": logs})
    if edit:
        from experiments.cale.limb_data import replay

        originals = preflight.read(folder / f"base-{job}.json")
        for r, prior in zip(results, originals["results"], strict=True):
            replay(r, prior)
    record = {
        "seed": seed,
        "job": job,
        "phase": phase,
        "blocks": blocks,
        "input": lab_plan.digest(contract),
        "results": results,
    }
    full.atomic(dest, json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
    print(phase, seed, job, "complete", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "packed", "source"):
        cli.add_argument(name, type=Path)
    cli.add_argument("seed", type=int, choices=tuple(p.SEEDS))
    cli.add_argument("job", type=int, choices=range(3))
    cli.add_argument("phase", choices=("base", "edit"))
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        run(**vars(cli.parse_args()))
