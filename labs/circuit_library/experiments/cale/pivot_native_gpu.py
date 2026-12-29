"""Unedited Qwen4 reference with identical prompt packing for every future arm."""

import argparse
import json
import time
from pathlib import Path

import torch

from experiments.cale import full, lab_plan, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_gpu as run
from experiments.cale import pivot_replica as p
from experiments.cale.causal_stats import check


def setup(packed, source, job):
    lm, head, tok = run.load(packed)
    prepared = p.inputs(tok)
    meta = [spec for seq, spec in prepared]
    p.verify(meta)
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    words = [w for items in p.panels() for w in items[job::3]]
    batches = [
        run.batch(lm, seq[w])
        for (seq, _), items in zip(prepared, p.panels(), strict=True)
        for w in items[job::3]
    ]
    donors = [run.batch(lm, seq[p.p.DONOR]) for seq, _ in prepared]
    check(len(batches) == 64 and len(lm.layers) == 40, "architecture")
    return lm, head, meta, index, words, batches, donors


@torch.inference_mode()
def main(dest, packed, source, folder, job):
    t = time.monotonic()
    file = dest / f"native-{job}.json"
    check(not file.exists(), "duplicate")
    lm, head, meta, index, words, batches, _ = setup(packed, source, job)
    state = [b["initial"] for b in batches]
    scores = []
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, index, i)
        for j, b in enumerate(batches):
            h = st.forward(layer, b, state[j])
            state[j] = h.cpu()
            if i == 39:
                scores.append(run.output(lm, head, h, b))
            del h
        st.release(layer)
        st.progress(i, t)
    obj = {
        "job": job,
        "plan": lab_plan.digest(p.GATE),
        "input": lab_plan.digest(meta),
        "items": words,
        "scores": scores,
    }
    full.atomic(file, json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n")
    print("complete", job, round(time.monotonic() - t, 1), flush=True)


def cli():
    parser = argparse.ArgumentParser()
    for key in ("dest", "packed", "source", "folder"):
        parser.add_argument(key, type=Path)
    parser.add_argument("job", type=int, choices=range(3))
    torch.set_num_threads(2)
    return parser


if __name__ == "__main__":
    main(**vars(cli().parse_args()))
