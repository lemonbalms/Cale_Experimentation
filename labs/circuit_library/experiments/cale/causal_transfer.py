"""Prospective boundary check for the fixed second-round list-index mask."""

import argparse
import random
import time
from pathlib import Path

import numpy as np

from experiments.cale import causal_masks as cm
from experiments.cale import full, lab_plan, preflight
from experiments.cale.causal_stats import check, correct, interval

TASKS = ("index", "words", "letters", "sum")
SEEDS = (4999, 5003, 5009)


def build():
    data = []
    rng = random.Random(672110)
    for j in range(96):
        numbers = rng.sample(range(11, 96), 5)
        letters = rng.sample("abcdefghkmnprstuvwxyz", 5)
        k = rng.randrange(1, 5)
        reverse = (j // 2) % 2
        en = j % 2
        n = k + reverse
        expr = f"xs[::-1][{k}]" if reverse else f"xs[-{k}]"
        request = (
            "What value does this Python program print?"
            if en
            else "다음 파이썬 프로그램이 출력하는 값은?"
        )
        q = f"{request}\nxs = {numbers}\nprint({expr})"
        w = (
            f"In {numbers}, which number is {['first', 'second', 'third', 'fourth', 'fifth'][n - 1]} from the right?"
            if en
            else f"{numbers}에서 오른쪽 끝부터 세어 {n}번째에 있는 수는?"
        )
        a = f"{request}\nxs = {letters}\nprint({expr})"
        b = f"{request}\nxs = {numbers}\nprint(sum(xs))"
        answer = len(numbers) - n
        take = [answer] + rng.sample([i for i in range(5) if i != answer], 3)
        sums = [
            sum(numbers) + d
            for d in [0, *rng.sample([-20, -10, -3, -2, -1, 1, 2, 3, 10, 20], 3)]
        ]
        if j % 4 == 0:
            labels = rng.sample(range(4), 4)
        gold = labels[j % 4]
        order = rng.sample([1, 2, 3], 3)
        order.insert(gold, 0)
        for g, text in zip(TASKS, [q, w, a, b], strict=True):
            pool = letters if g == "letters" else numbers
            values = sums if g == "sum" else [pool[i] for i in take]
            data.append(
                {
                    "id": f"transfer-{g}-{j:03}",
                    "question": text,
                    "options": [str(values[i]) for i in order],
                    "gold": gold,
                    "group": g,
                    "phase": "a" if j < 48 else "b",
                }
            )
    check(len({r["question"] for r in data}) == 384, "transfer repeats")
    return data


def contract():
    return {
        "rows": lab_plan.digest(build()),
        "seeds": list(SEEDS),
        "policy": "fixed code-ratio-1024. Compare negative Python numeric indexing against identical value selection in prose, letter indexing, and Python sum. Assess selectivity by paired differences of losses.",
        "tasks": list(TASKS),
    }


def score(d):
    rows = build()
    check(d["plan"] == contract(), "transfer identity")
    keys = ["base", "code"] + [
        f"{kind}{i}" for kind in ("random", "matched") for i in range(3)
    ]
    check(set(d["results"]) == set(keys), "transfer arms")
    hits = {
        k: correct(rows, v).reshape(96, len(TASKS)) for k, v in d["results"].items()
    }
    diff = hits["base"] - hits["code"]
    out = {}
    rng = np.random.default_rng(4061)
    for i, g in enumerate(TASKS):
        values = {"loss": diff[:, i], "gap_from_index": diff[:, 0] - diff[:, i]}
        for key in ("random", "matched"):
            values["vs_" + key] = (
                np.mean([hits[key + str(j)][:, i] for j in range(3)], axis=0)
                - hits["code"][:, i]
            )
        out[g] = {
            "correct": {k: int(v[:, i].sum()) for k, v in hits.items()},
            "paired_pp": {
                k: interval(v, rng, stratified=True) for k, v in values.items()
            },
        }
    return out


def controls(root):
    root = root / "refine"
    name = preflight.read(root / "policy.json")["chosen"]["code"]
    check(name == "code-ratio-1024", "different mask")
    target = cm.load(root)[name]
    activity = np.load(root / "background.npy")
    masks = {"code": target}
    for j, seed in enumerate(SEEDS):
        masks[f"random{j}"] = cm.shuffle(target, seed)
        masks[f"matched{j}"] = cm.shuffle(target, seed, activity)
    return masks


def run(root, packed, source):
    import torch

    from experiments.cale import lab_stream as st

    check(preflight.read(root / "transfer-plan.json") == contract(), "freeze transfer")
    check(not (root / "transfer.json").exists(), "already run")
    with torch.inference_mode():
        start = time.monotonic()
        rows = build()
        bank = controls(root)
        lm, head, tok = st.load_trunk(packed)
        idx = preflight.check_index(
            preflight.read(source / "model.safetensors.index.json")
        )
        batches = []
        for g in TASKS:
            public = [
                {k: r[k] for k in ("id", "question", "options")}
                for r in rows
                if r["group"] == g
            ]
            batches.extend(st.blocks(lm, tok, public, 12))
        names = ["base", *bank]
        state = st.batch_state(batches, names)
        results = {k: {} for k in names}
        for i, layer in enumerate(lm.layers):
            layer.mlp.experts = st.raw_experts(source, idx, i)
            for k in names:
                keep = (
                    None if k == "base" else torch.as_tensor(~bank[k][i], device="cuda")
                )
                st.iterate(lm, head, layer, i, batches, state, k, keep, results)
            st.release(layer)
            st.progress(i, start)
        st.check_result(results, rows)
        d = {
            "plan": contract(),
            "masks": {k: cm.hashmask(v) for k, v in bank.items()},
            "results": results,
        }
        out = score(d)
        full.dump(root / "transfer.json", d)
        print("PASS", {g: v["correct"] for g, v in out.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("root", "packed", "source"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    path = args.root / "transfer-plan.json"
    if path.exists():
        check(preflight.read(path) == contract(), "changed experiment")
    else:
        full.dump(path, contract())
    run(**vars(args))
