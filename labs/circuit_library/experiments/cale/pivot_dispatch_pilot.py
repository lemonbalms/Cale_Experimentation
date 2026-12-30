"""Separate five-letter eligibility sample, never used for a model intervention."""

import json
import time
from pathlib import Path

import torch

from experiments.cale import full, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_dispatch as p
from experiments.cale import pivot_gpu as base
from experiments.cale import pivot_native_gpu as cli
from experiments.cale.causal_stats import check


@torch.inference_mode()
def run(dest: Path, packed, source, folder, job):
    path = dest / "eligibility.json"
    check(job == 0 and not path.exists(), "pilot")
    lm, head, tok = base.load(packed)
    seq, m = p.inputs(tok)
    check(m == p.frozen(), "pilot digest")
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    words = [w for four in p.PLAN["panels"][0] for w in four]
    batches = [base.batch(lm, [seq[w][0] for w in words[k : k + 64]]) for k in (0, 64)]
    states = [b.pop("initial") for b in batches]
    t = time.monotonic()
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, index, i)
        states = [st.forward(layer, b, x) for b, x in zip(batches, states, strict=True)]
        st.release(layer)
        st.progress(i, t)
    result = {
        "meta": m,
        "words": words,
        "scores": [
            base.output(lm, head, x, b) for b, x in zip(batches, states, strict=True)
        ],
    }
    full.atomic(path, json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    run(**vars(cli.cli().parse_args()))
