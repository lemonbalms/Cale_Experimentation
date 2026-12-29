"""Single grouped MoE invocation shared by clean, controls and edits at every layer."""

import json
import time

import torch

from experiments.cale import full, lab_plan, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_gate as gate
from experiments.cale import pivot_joint as p
from experiments.cale import pivot_native_gpu as base
from experiments.cale import pivot_path_gpu as edit
from experiments.cale.causal_stats import check


def mix(h, i, e):
    z = h.unflatten(0, (8, 2))
    if i <= 15:
        check(z.equal(z[0].expand_as(z)), "unequal clean states")
    if i == 15:
        clean = h[:4]
        h = h.clone()
        z = h.unflatten(0, (8, 2))
        for k, tag in enumerate(p.TAGS[1:5], 1):
            z[k] = edit.source(clean, e, tag)[2:4]
        for k in range(5, 8):
            z[k] = z[1]
    check(z[4].equal(z[0]), "undo drift")
    for k, exit_ in enumerate(p.CUTS, 5):
        if i <= exit_:
            check(z[k].equal(z[1]), "premature drift")
        if i == exit_:
            z[k, :, :e] = z[0, :, :e]
    return h


@torch.inference_mode()
def main(dest, packed, source, folder, job):
    t = time.monotonic()
    path = dest / f"joint-{job}.json"
    check(not path.exists(), "duplicate")
    p.study.native(dest.parent)
    prior = {}
    for j in range(3):
        gate.r.read(dest / f"path-{j}.json", prior)
    check(prior == p.PLAN["previous"], "parent records")
    lm, head, tok = base.run.load(packed)
    prepared = gate.p.inputs(tok)
    meta = [spec for seq, spec in prepared]
    gate.p.verify(meta)
    ix = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    batches = [
        (base.run.batch(lm, seq[w][2:4] * 8), spec["start"][2])
        for (seq, spec), items in zip(prepared, gate.p.panels(), strict=True)
        for w in items[job::3]
    ]
    state = [b["initial"] for b, e in batches]
    check(
        len(batches) == 64 and all(b["x"].shape == (16, e + 18) for b, e in batches),
        "shape",
    )
    scores = []
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, ix, i)
        for j, (b, e) in enumerate(batches):
            h = mix(st.forward(layer, b, state[j]), i, e)
            state[j] = h.cpu()
            if i == 39:
                rec = base.run.output(lm, head, h, b)
                check(all(v[:2] == v[8:10] for v in rec.values()), "undo scores")
                scores.append(rec)
            del h
        st.release(layer)
        st.progress(i, t)
    check(len(scores) == 64 and len(lm.layers) == 40, "scores")
    result = {
        **gate.metadata(job, meta),
        "study": lab_plan.digest(p.PLAN),
        "layers": 40,
        "scores": scores,
    }
    full.atomic(path, json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, round(time.monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    main(**vars(base.cli().parse_args()))
