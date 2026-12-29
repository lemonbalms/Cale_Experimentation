"""Score fresh originals before evaluating stored letter directions."""

import argparse
import json
import time
from functools import partial
from pathlib import Path

import torch

from experiments.cale import (
    atlas_calib,
    bank_gpu,
    full,
    lab_plan,
    preflight,
    relay_runtime,
)
from experiments.cale import atlas_plan as p
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check


def original(states, i, log):
    pass


@torch.inference_mode()
def run(folder, packed, source, seed, job, phase):
    t = time.monotonic()
    dest = folder / f"{phase}-{job}.json"
    check(folder.name == p.SEEDS[seed] and not dest.exists(), "destination")
    direct, star, calibration = atlas_calib.inventory(folder.parent / "atlas-224")
    check(calibration == p.inputs()["calibration"], "calibration")
    blocks = list(range(job, 48, 3))
    branches = [original] * len(blocks)
    if phase == "edit":
        from experiments.cale.atlas_paths import authorize, expand

        authorize(folder.parent)
        branches = [
            partial(expand, pair=p.PAIRS[k % 6], direct=direct, star=star)
            for k in blocks
        ]
    lm, head, tok = st.load_trunk(packed)
    ids, contract = p.tokens(seed, tok)
    check(contract == p.inputs()["panels"][str(seed)], "input")
    cases = [bank_gpu.start_case(lm, ids, k, "edit") for k in blocks]
    ix = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    check(len(lm.layers) == 40, "layers")
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, ix, i)
        for item, fn in zip(cases, branches, strict=True):
            bank_gpu.step(layer, i, item, fn)
        st.release(layer)
        st.progress(i, t)
    results = [
        bank_gpu.end_case(lm, head, item, fn)
        for item, fn in zip(cases, branches, strict=True)
    ]
    if phase == "edit":
        ref = preflight.read(folder / f"base-{job}.json")
        for r, base in zip(results, ref["results"], strict=True):
            z = r["scores"]
            check(
                r["prefix"] == base["prefix"]
                and all(z[k] == v for k, v in base["scores"].items()),
                "baseline replay",
            )
            for m in r["checks"]:
                check(
                    z[m + ".u.rescue"] == z[m + ".add"]
                    and z[m + ".u.revert"] == z["l"],
                    "restore",
                )
    obj = {
        "job": job,
        "seed": seed,
        "phase": phase,
        "contract": lab_plan.digest(contract),
        "calibration": lab_plan.digest(calibration),
        "blocks": blocks,
        "results": results,
    }
    full.atomic(dest, json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n")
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
