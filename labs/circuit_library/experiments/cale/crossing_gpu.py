"""Unmodified endpoints first. Authorize interventions only on a frozen native gate."""

import json
import time

import torch

from experiments.cale import bank_probe, duet_probe, full, lab_plan
from experiments.cale import crossing_data as data
from experiments.cale import crossing_plan as p
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check


def common(states):
    for j in range(0, len(states), 4):
        for a, b, n in p.old.PREFIXES:
            check(
                torch.equal(states[j + a][:, :n], states[j + b][:, :n]),
                "prefix mismatch",
            )


@torch.inference_mode()
def run(folder, packed, source, seed, job, phase):
    t = time.monotonic()
    dest = folder / f"{phase}-{job}.json"
    check(folder.name == p.SEEDS[seed] and not dest.exists(), "destination")
    edit = phase != "base"
    if edit:
        from experiments.cale.crossing_ops import Branches

        arms = Branches(folder, phase, job)
    lm, head, tok = st.load_trunk(packed)
    ids, info = p.tokens(seed, tok)
    check(info == data.inputs()[str(seed)], "tokens")
    blocks = list(range(job, 48, 3))
    meta = {i: [bank_probe.batch(lm, t) for t in ids[i]] for i in blocks}
    native = {i: [q["states"]["native"] for q in cases] for i, cases in meta.items()}
    for cases in meta.values():
        for q in cases:
            q["states"].clear()

    def step(i, layer):
        if edit and i >= 27:
            arms.advance(i, layer, meta, native)
            return
        for k in blocks:
            native[k] = [
                st.forward(layer, b, x).cpu()
                for b, x in zip(meta[k], native[k], strict=True)
            ]
            common(native[k])

    duet_probe.stream(lm, source, t, step)

    def decode(k, states):
        return [
            st.decode(lm, head, x.cuda(), b)[0]
            for b, x in zip(meta[k], states, strict=True)
        ]

    if edit:
        results = arms.finish(decode, blocks)
    else:
        results = {
            "clean": [decode(k, native[k]) for k in blocks],
            "checked_layers": 40,
        }
    rec = {
        "seed": seed,
        "job": job,
        "phase": phase,
        "blocks": blocks,
        "input": lab_plan.digest(info),
        "results": results,
    }
    full.atomic(dest, json.dumps(rec, allow_nan=False, separators=(",", ":")) + "\n")
    print(phase, seed, job, "complete", flush=True)


if __name__ == "__main__":
    duet_probe.cli(run, p.SEEDS, ("base", "full", "position"))
