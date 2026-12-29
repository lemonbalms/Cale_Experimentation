"""Independent reference on both expanded cohorts, before any intervention."""

import sys
from pathlib import Path

import torch

from experiments.cale import full, lab_plan, preflight, relay_runtime
from experiments.cale import lab_stream as st
from experiments.cale import legend_native as n
from experiments.cale import lookup_plan as p
from experiments.cale.causal_stats import check


def batches(seed, job, tok, lm, spec=p):
    if hasattr(spec, "batch_inputs"):
        rows, ids, info = spec.batch_inputs(seed, tok)
    else:
        rows = spec.m.p.generate(seed)
        ids, info = n.encode(rows, "tag", tok)
    check(
        lab_plan.digest(info) == spec.INPUTS[seed]
        and len({tuple(t[-spec.WIDTH :]) for t in ids}) == 1,
        "different input",
    )
    check(all(layer.ple is None for layer in lm.layers[20:]), "extra token source")
    for t, row in zip(ids, rows, strict=True):
        for j in range(4):
            q = -40 + 7 * j
            check(
                tok.decode([t[q]]).strip(" [") == row["letters"][j]
                and tok.decode(t[q + 3 : q + 5]) == row["options"][j]
                and tok.decode([t[q + 5]]) in (" ", "\n"),
                "layout",
            )
    return rows, n.prepare(lm, rows, ids, job), info


@torch.inference_mode()
def run(folder, packed, source, job, spec=p):
    seed = spec.verify(folder)
    path = folder / f"plain-{job}.json"
    check(not path.exists(), "existing reference")
    lm, head, tok = st.load_trunk(packed)
    rows, blocks, info = batches(seed, job, tok, lm, spec)
    ix = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    states = st.batch_state(blocks, ["base"])
    for b in blocks:
        del b["initial"]
    scores = {"base": {}}
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, ix, i)
        st.iterate(lm, head, layer, i, blocks, states, "base", None, scores)
        st.release(layer)
    st.check_result(scores, [r for r in rows if r["block"] % 3 == job])
    full.dump(
        path,
        {
            "seed": seed,
            "input": info,
            "rows": lab_plan.digest(rows),
            "rules": spec.SIGNED[seed],
            "scores": scores["base"],
        },
    )
    print("reference", seed, job, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        run(*map(Path, sys.argv[1:4]), int(sys.argv[4]))
