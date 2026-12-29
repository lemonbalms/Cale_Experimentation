"""Run fresh baselines or the same inputs under copy and activation controls."""

import json
import time

import torch

from experiments.cale import (
    atlas_calib,
    duet_ops,
    duet_probe,
    full,
    lab_plan,
    limb_gpu,
    readmap_gpu,
)
from experiments.cale import lab_stream as st
from experiments.cale import locus_data as data
from experiments.cale import locus_plan as p
from experiments.cale.causal_stats import check


@torch.inference_mode()
def run(folder, packed, source, seed, job, phase):
    t = time.monotonic()
    dest = folder / f"{phase}-{job}.json"
    check(folder.name == p.SEEDS[seed] and not dest.exists(), "destination")
    pilot = p.previous()
    root = folder.parent
    edit = phase == "edit"
    if edit:
        from experiments.cale import locus_paths as paths

        prior = paths.authorize(folder, job)
    vectors, _, meta = atlas_calib.inventory(root / "atlas-224")
    check(
        meta == p.trio_plan.old.old.previous.inputs()["calibration"],
        "frozen directions",
    )
    spaces, fit = readmap_gpu.calibrated(root)
    check(fit == p.FIT, "frozen fit")
    lm, head, tok = st.load_trunk(packed)
    ids, c = p.tokens(seed, tok)
    check(c == data.inputs()[str(seed)], "tokens")
    copies, checks = {}, {}
    for i in p.SITES:
        copies[i], checks[str(i)] = readmap_gpu.prepare(
            lm.layers[i].self_attn.v_proj, spaces[i]
        )
    data.verify_matrix(checks, pilot)
    blocks = list(range(job, 48, 3))
    cases = {k: limb_gpu.initial(lm, ids, k) for k in blocks}
    arms = {}

    def step(i, layer):
        for k, item in cases.items():
            states, info, _, _ = item
            if i == 24:
                x, y = duet_ops.endpoint(
                    layer,
                    info["0"],
                    *duet_probe.labels(states, p.PAIRS[k % 6], vectors),
                )
                check(
                    torch.equal(duet_ops.splice(x, y), y) and not torch.equal(x, y),
                    "U only",
                )
            if not edit or i <= 24:
                limb_gpu.step(layer, i, item, None, None, False)
                if i == 24:
                    states.update(l=x, u1=y)
                    if edit:
                        arms[k] = paths.Trial(states, info)
            else:
                arms[k].advance(layer, i, copies.get(i))
        if i in p.SITES:
            check(
                readmap_gpu.fingerprint(layer.self_attn.v_proj.weight)
                == checks[str(i)]["weight"],
                "original matrix drift",
            )

    duet_probe.stream(lm, source, t, step)
    results = []
    for idx, (k, (states, info, prefix, _)) in enumerate(cases.items()):

        def decode(key, h, metadata=info):
            return st.decode(lm, head, h.cuda(), limb_gpu.context(metadata, key))[0]

        if edit:
            check(not any(prefix), "initial prefix")
            r = arms[k].finish(decode, prior[idx])
        else:
            r = {
                "prefix": prefix,
                "scores": {key: decode(key, h) for key, h in states.items()},
            }
        results.append(r)
    record = {
        "seed": seed,
        "job": job,
        "phase": phase,
        "blocks": blocks,
        "input": lab_plan.digest(c),
        "fit": fit,
        "basis": checks,
        "results": results,
    }
    full.atomic(dest, json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
    print(phase, seed, job, "complete", flush=True)


if __name__ == "__main__":
    duet_probe.cli(run, p.SEEDS, ("base", "edit"))
