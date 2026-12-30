"""Unmodified grouped-BF16 Qwen4 on fixed matched and screening panels."""

import hashlib
import json
import time

import torch

from experiments.cale import full, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_gpu as base
from experiments.cale import pivot_native_gpu as cli
from experiments.cale import pivot_screen as p
from experiments.cale.causal_stats import check


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"screen-{job}.json"
    check(not path.exists() and dest.name == "pivot-366", "destination")
    lm, head, tok = base.load(packed)
    seq, m = p.inputs(tok)
    check(m == p.frozen() and len(lm.layers) == 40, "layout")
    idx = source / "model.safetensors.index.json"
    index = preflight.check_index(preflight.read(idx))
    rows = [base.batch(lm, [seq[w] for w in batch]) for batch in p.batches()[job::3]]
    states = [b.pop("initial").cpu() for b in rows]
    check(
        len(states) == 80 and sum(h.nbytes for h in states) < 6 * 2**30, "host budget"
    )
    t = time.monotonic()
    scores = []
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, index, i)
        for k, b in enumerate(rows):
            out = st.forward(layer, b, states[k])
            if i == 39:
                scores.append(base.output(lm, head, out, b))
            states[k] = out.cpu()
            del out
        st.release(layer)
        st.progress(i, t)
    result = {
        "index": hashlib.sha256(idx.read_bytes()).hexdigest(),
        "job": job,
        "input": m,
        "batches": list(range(job, 240, 3)),
        "scores": scores,
    }
    full.atomic(path, json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, round(time.monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    run(**vars(cli.cli().parse_args()))
