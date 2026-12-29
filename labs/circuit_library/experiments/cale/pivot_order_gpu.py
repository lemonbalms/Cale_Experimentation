"""Natural paired questions without a source transplant. No padding or output filtering."""

import json
import time

import torch

from experiments.cale import full, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_native_gpu as base
from experiments.cale import pivot_order as p
from experiments.cale.causal_stats import check


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    start = time.monotonic()
    path = dest / f"order-{job}.json"
    check(not path.exists(), "existing result")
    lm, head, tok = base.run.load(packed)
    inputs, meta = p.inputs(tok)
    check(meta == p.frozen() and len(lm.layers) == 40, "native inputs")
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    spec = p.metadata(job)
    states = []
    batches = []
    for panel in spec["words"]:
        for label in p.CONDITIONS:
            seq = [row for w in panel for row in inputs[label][w]]
            check(
                len({tuple(x) for x in seq}) == 64 and len(set(map(len, seq))) == 1,
                "unpadded",
            )
            b = base.run.batch(lm, seq)
            states.append(b.pop("initial").cpu())
            batches.append(b)
    scores = []
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, index, i)
        for j, b in enumerate(batches):
            h = st.forward(layer, b, states[j])
            states[j] = h.cpu()
            if i == 39:
                scores.append(base.run.output(lm, head, h, b))
            del h
        st.release(layer)
        st.progress(i, start)
    check(len(scores) == 2 * len(p.CONDITIONS), "batches")
    full.atomic(
        path,
        json.dumps(spec | {"scores": scores}, separators=(",", ":"), allow_nan=False)
        + "\n",
    )
    print("done", job, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run(**vars(base.cli().parse_args()))
