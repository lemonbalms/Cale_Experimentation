"""Rerun raw Qwen4 with global input row edits and paired layer-23 path controls."""

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from experiments.cale import (
    full,
    lab_plan,
    legend_native,
    match_gpu,
    preflight,
    relay_runtime,
)
from experiments.cale import lab_stream as st
from experiments.cale import lexical_lookup as lookup
from experiments.cale import lexical_plan as plan
from experiments.cale import lexical_report as report
from experiments.cale import recombine_gpu as cross
from experiments.cale import recombine_plan as p
from experiments.cale.causal_stats import check

KEYS = report.KEYS


def initial(lm, blocks, edits):
    state = {"base": [b["initial"] for b in blocks]}
    for arm in plan.WEIGHTS:
        if lookup.select(edits["token"], "token", arm) is None:
            state[arm] = state["base"].copy()
            continue
        values = []
        with lookup.install(lm, edits, "token", arm):
            for b in blocks:
                h, kw = st.prepare(lm, b["x"])
                check(
                    torch.equal(kw["ple_input_ids"], b["x"])
                    and torch.equal(b["kw"]["ple_input_ids"], b["x"]),
                    "token ids changed",
                )
                values.append(h)
        state[arm] = values
    return state


def fork(states, side):
    """Transfer the weight edit's realized effect at the two letters in both directions."""
    logs = []
    where = p.positions(side)
    for key in plan.PATHS:
        states[key] = []
    for x, y in zip(states["base"], states["token"], strict=True):
        record = {}
        variants = match_gpu.paths(x.cuda(), y.cuda(), where, record)
        check(set(variants) == set(plan.PATHS), "path arms")
        for k, v in variants.items():
            states[k].append(v.cpu())
        logs.append(record)
    return logs


def validate(scores, base):
    check(set(scores) == set(KEYS), "incomplete arms")
    check(scores["base"] == scores["undo"] == scores["revert"] == base, "native replay")
    check(scores["rescue"] == scores["token"], "rescue drift")


def trial(lm, head, blocks, ref, side, edits, load, out, stamp, smoke):
    start = time.monotonic()
    job, seed = ref["job"], ref["seed"]
    dst = out / f"lexical-{seed}-{side}-{job}.json"
    check(smoke or not dst.exists(), "prior measurement")
    ids = [key for b in blocks for key in b["ids"]]
    check(ids == list(ref["scores"]) and len(set(ids)) == len(ids), "input order")
    states = initial(lm, blocks, edits)
    times = []
    logs = None
    scores = {k: {} for k in KEYS}
    for i in range(40):
        layer = load(i)
        for key in states:
            if i == 1 and key != "base":
                with lookup.install(lm, edits, "ngram", key):
                    st.iterate(lm, head, layer, i, blocks, states, key, None, scores)
            else:
                st.iterate(lm, head, layer, i, blocks, states, key, None, scores)
        if i == 23:
            logs = fork(states, side)
        st.release(layer)
        if i in (1, 23, 29, 34, 39):
            times.append(round(time.monotonic() - start, 3))
    validate(scores, ref["scores"])
    obj = {
        "seed": seed,
        "job": job,
        "side": side,
        "replay": stamp,
        "reference": ref["reference"],
        "keys": list(KEYS),
        "ids": ids,
        "logs": logs,
        "scores": [[scores[k][idx] for idx in ids] for k in KEYS],
        "seconds": times,
    }
    if not smoke:
        full.atomic(dst, json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n")
    print(
        "lexical", seed, job, side, "smoke" if smoke else "verified", times, flush=True
    )
    gc.collect()


@torch.inference_mode()
def run(folder, out, packed, source, job, smoke):
    stamp = report.certificate()
    cpu = preflight.read(p.ROOT / "lexical-cpu.json")
    seed = p.verify(folder)
    native = cross.gate(folder.parent)
    check(lab_plan.digest(native) == plan.RULES["native"], "different native trials")
    reference = preflight.read(folder / f"plain-{job}.json")
    lm, head, tok = st.load_trunk(packed)
    examples, ids, info = p.batch_inputs(seed, tok)
    check(lab_plan.digest(info) == p.INPUTS[seed], "wrong tokenizer")
    edits, ix = lookup.validate(lm, tok, source, ids, seed, cpu)
    blocks = legend_native.prepare(lm, examples, ids, job)
    if smoke:
        blocks = blocks[:4]
    for b in blocks:
        check(
            [r["id"] for r in examples[b["offset"] : b["offset"] + 8]] == b["ids"],
            "batch order",
        )
    lookup.check_batch(lm, edits, blocks[0]["x"])
    ref = {
        "seed": seed,
        "job": job,
        "reference": lab_plan.digest(reference),
        "scores": {k: reference["scores"][k] for b in blocks for k in b["ids"]},
    }

    def load(i):
        layer = lm.layers[i]
        layer.mlp.experts = st.raw_experts(source, ix, i)
        return layer

    for side in p.SIDES:
        trial(lm, head, blocks, ref, side, edits[side], load, out, stamp, smoke)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "out", "packed", "source"):
        parser.add_argument(name, type=Path)
    parser.add_argument("job", type=int, choices=(0, 1, 2))
    parser.add_argument("--smoke", action="store_true")
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        run(**vars(parser.parse_args()))
