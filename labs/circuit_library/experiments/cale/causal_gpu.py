"""Matched interventions on the full text checkpoint. Evaluation labels never enter forward calls."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from experiments.cale import causal_masks as cm
from experiments.cale import causal_plan as p
from experiments.cale import full, lab_plan, preflight
from experiments.cale import lab_stream as st


def controls(root, phase, groups):
    masks = cm.load(root)
    if phase == "dev":
        return {v: masks[v] for g in groups for v in cm.variants(g, root)}
    policy = preflight.read(root / "policy.json")
    if policy["candidates"] != preflight.read(root / "candidates.json"):
        raise ValueError("selection changed")
    result = {}
    activity = np.load(root / "background.npy")
    for g in groups:
        if policy["chosen"][g] not in cm.variants(g, root):
            raise ValueError("invalid policy")
        m = masks[policy["chosen"][g]]
        result[g] = m
        for j, seed in enumerate(p.SEEDS):
            result[g + f"-random{j}"] = cm.shuffle(m, seed)
        result[g + "-matched"] = cm.shuffle(m, p.SEEDS[0], activity)
        if any(
            not np.array_equal(m.sum(-1), v.sum(-1))
            for k, v in result.items()
            if k.startswith(g + "-")
        ):
            raise ValueError("budget")
    return result


def trial_masks(root, group):
    masks = controls(root, "a+b", [group])
    chosen = preflight.read(root / "policy.json")["chosen"]
    maps = cm.load(root)
    union = np.logical_or.reduce([maps[k] for k in chosen.values()])
    masks["joint"] = union
    masks["reinsert"] = union & ~masks[group]
    masks["patch"] = masks["swap"] = union
    if group == p.TARGETS[0]:
        masks["restore"] = union
    if (root / "refinement.json").exists():
        # Retest the old selection on the exact same unseen panels, including all controls.
        prior = controls(root.parent, "a+b", [group])
        masks.update({"prior-" + key: v for key, v in prior.items()})
    return masks


def prepare(root, packed, source, phase):
    rows = p.rows(root, phase)
    lm, head, tok = st.load_trunk(packed)
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    batches = []
    for g in p.GROUPS:
        for panel in phase.split("+"):
            public = [
                {k: r[k] for k in ("id", "question", "options")}
                for r in rows
                if r["phase"] == panel and r["group"] == g
            ]
            batches.extend(st.blocks(lm, tok, public, 12))
    return rows, lm, head, index, batches


@torch.inference_mode()
def run(root, packed, source, phase, groups):
    clock = time.monotonic()
    finish = {g: root / f"{phase}-{g}.json" for g in groups}
    if phase == "dev" and (root / "policy.json").exists():
        raise ValueError("dev closed")
    rows, lm, head, index, batches = prepare(root, packed, source, phase)
    deletions = controls(root, phase, groups)
    names = ["base", *deletions]
    state = st.batch_state(batches, names)
    results = {n: {} for n in names}
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, index, i)
        for k in names:
            mask = (
                None
                if k == "base"
                else torch.as_tensor(~deletions[k][i], device="cuda")
            )
            st.iterate(lm, head, layer, i, batches, state, k, mask, results)
        st.release(layer)
        st.progress(i, clock)
    st.check_result(results, rows)
    for g in groups:
        record = {
            k: v
            for k, v in results.items()
            if k == "base" or k == g or k.startswith(g + "-")
        }
        meta = {k: cm.hashmask(v) for k, v in deletions.items() if k in record}
        data = {
            "panel": lab_plan.digest(rows),
            "masks": meta,
            "results": record,
            "seconds": time.monotonic() - clock,
            "peak": torch.cuda.max_memory_allocated(),
        }
        full.dump(finish[g], data)
        print(
            g,
            {k: round(cm.by_group(rows, v)[g]["acc"], 3) for k, v in record.items()},
            flush=True,
        )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    for k in ("root", "packed", "source"):
        arg.add_argument(k, type=Path)
    arg.add_argument("phase", choices=["dev", "a+b"])
    arg.add_argument("groups", choices=p.TARGETS, nargs="+")
    run(**vars(arg.parse_args()))
