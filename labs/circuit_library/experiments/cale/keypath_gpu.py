"""Fresh native panels and subsequent interventions at the entrance to each layer."""

import json
import time

import torch

from experiments.cale import atlas_calib, full, lab_plan, limb_gpu
from experiments.cale import duet_probe as probe
from experiments.cale import keypath_data as data
from experiments.cale import keypath_plan as p
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check


@torch.inference_mode()
def run(folder, packed, source, seed, job, phase):
    t = time.monotonic()
    dest = folder / f"{phase}-{job}.json"
    check(folder.name == p.SEEDS[seed] and not dest.exists(), "destination")
    data.validated(folder.parent)
    vectors, _, meta = atlas_calib.inventory(folder.parent / "atlas-224")
    check(meta == p.trio_plan.old.old.previous.inputs()["calibration"], "calibration")
    edit = phase == "edit"
    if edit:
        from experiments.cale.keypath_report import authorize

        from experiments.cale import keypath_paths as paths

        authorize(folder.parent)
    lm, head, tok = st.load_trunk(packed)
    ids, c = p.tokens(seed, tok)
    check(c == data.inputs()[str(seed)], "tokens")
    blocks = list(range(job, 48, 3))
    cases = {k: limb_gpu.initial(lm, ids, k) for k in blocks}
    branches = {}

    def step(i, layer):
        for k, item in cases.items():
            states, info, _, log = item
            if edit and i == 24:
                branches[k] = paths.create(
                    layer, states, info, p.PAIRS[k % 6], vectors, log
                )
            if edit and i > 24:
                paths.advance(branches[k], layer, i, info, log)
            limb_gpu.step(layer, i, item, None, None, False)

    probe.stream(lm, source, t, step)
    results = []
    for k, (states, info, prefix, log) in cases.items():
        if edit:
            states.update(paths.finish(branches.pop(k)))
        check(set(states) == set(p.ARMS if edit else p.INPUTS), "labels")
        z = {
            key: st.decode(lm, head, h.cuda(), limb_gpu.context(info, key))[0]
            for key, h in states.items()
        }
        results.append({"scores": z, "prefix": prefix, "checks": log})
    if edit:
        originals = p.preflight.read(folder / f"base-{job}.json")
        for row, base in zip(results, originals["results"], strict=True):
            data.replay(row, base)
    record = {
        "seed": seed,
        "job": job,
        "phase": phase,
        "blocks": blocks,
        "input": lab_plan.digest(c),
        "results": results,
        "previous": data.PROBE,
    }
    full.atomic(dest, json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
    print(phase, seed, job, "complete", flush=True)


if __name__ == "__main__":
    probe.cli(run, p.SEEDS, ("base", "edit"))
