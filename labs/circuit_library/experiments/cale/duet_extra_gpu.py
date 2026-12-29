"""Explore which of the remaining exposures accounts for the bypass cases."""

import json
import time

import torch

from experiments.cale import atlas_calib, duet_read, full, lab_plan, limb_gpu
from experiments.cale import duet_extra as read
from experiments.cale import duet_ops as op
from experiments.cale import duet_plan as p
from experiments.cale import duet_probe as probe
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check


@torch.inference_mode()
def run(folder, packed, source, seed, job):
    t = time.monotonic()
    dest = folder / f"extra-{job}.json"
    check(folder.name == read.PANELS[seed] and not dest.exists(), "destination")
    prior = duet_read.reference(folder.parent, seed, job)
    vectors, _, meta = atlas_calib.inventory(folder.parent / "atlas-224")
    check(meta == p.old.previous.inputs()["calibration"], "calibration")
    lm, head, tok = st.load_trunk(packed)
    ids, c = p.tokens(seed, tok)
    from experiments.cale import duet_data

    check(c == duet_data.inputs()[str(seed)], "tokens")
    blocks = list(range(job, 48, 3))
    cases = {k: limb_gpu.initial(lm, ids, k) for k in blocks}

    def step(i, layer):
        for k, item in cases.items():
            if i < 24:
                limb_gpu.step(layer, i, item, None, None, False)
            elif i == 24:
                s, info, prefix, _ = item
                check(not any(prefix), "prefix")
                l, plus = probe.labels(s, p.PAIRS[k % 6], vectors)
                cases[k] = (
                    op.Routes(*op.endpoint(layer, info["0"], l, plus), read.PATHS),
                    info["0"],
                )
            else:
                op.advance(layer, i, item)

    probe.stream(lm, source, t, step)
    scores = []
    for k, (model, meta) in cases.items():
        z = {
            tag: st.decode(lm, head, h.cuda(), meta)[0]
            for tag, h in model.finish().items()
        }
        read.replay(z, prior["results"][prior["blocks"].index(k)]["scores"])
        scores.append(z)
    rec = {
        "job": job,
        "seed": seed,
        "blocks": blocks,
        "scores": scores,
        "source": lab_plan.digest(prior),
        "rules": lab_plan.digest(read.RULES),
    }
    full.atomic(dest, json.dumps(rec, allow_nan=False, separators=(",", ":")) + "\n")
    print("extra complete", seed, job, flush=True)


if __name__ == "__main__":
    probe.cli(run, read.PANELS)
