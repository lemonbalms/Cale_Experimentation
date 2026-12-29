"""Paired projection and full-source bridge before acquiring new lists."""

import json
import time

import torch

from experiments.cale import (
    atlas_calib,
    duet_data,
    duet_extra,
    duet_ops,
    duet_plan,
    duet_probe,
    full,
    lab_plan,
    limb_gpu,
    trio_attention,
)
from experiments.cale import lab_stream as st
from experiments.cale import trio_replay as r
from experiments.cale.causal_stats import check


@torch.inference_mode()
def run(folder, packed, source, seed, job):
    t = time.monotonic()
    dest = folder / f"probe-{job}.json"
    check(folder.name == r.PANELS[seed] and not dest.exists(), "output")
    prior = r.reference(folder.parent, seed, job)
    vectors, _, meta = atlas_calib.inventory(folder.parent / "atlas-224")
    check(meta == duet_plan.old.previous.inputs()["calibration"], "calibration")
    lm, head, tok = st.load_trunk(packed)
    ids, c = duet_plan.tokens(seed, tok)
    check(c == duet_data.inputs()[str(seed)], "tokens")
    blocks = list(range(job, 24, 3))
    cases = {k: limb_gpu.initial(lm, ids, k) for k in blocks}

    def step(i, layer):
        for k, item in cases.items():
            if i < 24:
                limb_gpu.step(layer, i, item, None, None, False)
            elif i == 24:
                states, info, prefix, _ = item
                check(not any(prefix), "prefix")
                h = duet_probe.labels(states, duet_plan.PAIRS[k % 6], vectors)
                x, y = duet_ops.endpoint(layer, info["0"], *h)
                cases[k] = (
                    trio_attention.Transfers(x, y, info["0"], r.PATHS, (27, 31)),
                    duet_ops.Routes(x, y, duet_extra.PATHS),
                )
            else:
                proj, model = item
                proj.advance(i, layer)
                duet_ops.advance(layer, i, (model, proj.info))

    duet_probe.stream(lm, source, t, step)
    scores = []
    for proj, model in cases.values():
        states = proj.finish() | {
            "route." + key: h for key, h in model.finish().items()
        }
        scores.append(
            {
                key: st.decode(lm, head, h.cuda(), proj.info)[0]
                for key, h in states.items()
            }
        )
    record = {
        "job": job,
        "seed": seed,
        "blocks": blocks,
        "rules": lab_plan.digest(r.RULES),
        "sources": prior[1],
        "scores": scores,
    }
    r.validate(seed, job, record, prior)
    full.atomic(dest, json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
    print("probe complete", seed, job, flush=True)


if __name__ == "__main__":
    duet_probe.cli(run, r.PANELS)
