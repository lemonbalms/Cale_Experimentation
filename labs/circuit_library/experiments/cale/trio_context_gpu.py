"""Explore the role of the third read under each pre-existing pair configuration."""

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
    trio_attention,
    trio_data,
    trio_plan,
)
from experiments.cale import lab_stream as st
from experiments.cale import trio_context as r
from experiments.cale.causal_stats import check


@torch.inference_mode()
def run(folder, packed, source, seed, job):
    t = time.monotonic()
    dest = folder / f"context-{job}.json"
    check(folder.name == r.PANELS[seed] and not dest.exists(), "output")
    prior = r.reference(folder.parent, seed, job)
    vectors, _, meta = atlas_calib.inventory(folder.parent / "atlas-224")
    check(meta == trio_plan.old.old.previous.inputs()["calibration"], "calibration")
    lm, head, tok = st.load_trunk(packed)
    ids, c = trio_plan.tokens(seed, tok)
    check(c == trio_data.inputs()[str(seed)], "tokens")
    blocks = list(range(job, 48, 3))
    cases = {k: limb_gpu.initial(lm, ids, k) for k in blocks}

    def step(i, layer):
        for k, item in cases.items():
            if i < 24:
                limb_gpu.step(layer, i, item, None, None, False)
            elif i == 24:
                states, info, prefix, _ = item
                check(not any(prefix), "prefix")
                h = duet_probe.labels(states, trio_plan.PAIRS[k % 6], vectors)
                x, y = duet_ops.endpoint(layer, info["0"], *h)
                cases[k] = (
                    trio_attention.Transfers(
                        x, y, info["0"], r.READS, trio_plan.TARGET
                    ),
                    duet_ops.Routes(x, y, r.PATHS),
                )
            else:
                proj, model = item
                proj.advance(i, layer)
                duet_ops.advance(layer, i, (model, proj.info))

    duet_probe.stream(lm, source, t, step)
    scores = []
    for proj, model in cases.values():
        states = model.finish() | {
            key.replace(".", ".read.", 1): h for key, h in proj.finish().items()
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
        "source": lab_plan.digest(prior),
        "scores": scores,
    }
    for z, src in zip(scores, prior["results"], strict=True):
        r.replay(z, src["scores"])
    full.atomic(dest, json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
    print("context complete", seed, job, flush=True)


if __name__ == "__main__":
    duet_probe.cli(run, r.PANELS)
