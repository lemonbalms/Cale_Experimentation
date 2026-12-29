"""Replay numerical mediation before treating the constant expert grid as eligible."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.cale import bank_plan as p
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check
from experiments.cale.recombine_data import strength

ROOT = Path(__file__).parent
STAGES = {"gate", "up", "product", "down", "expert"}


def validate(v):
    check(set(v) == {"first", "masks", "loads", "scores"}, "fields")
    masks, scores = v["masks"], v["scores"]
    check(
        set(masks) == set(p.PAIRS)
        and all(
            set(m) == set(p.FIELDS)
            and all(type(z) is int and 0 <= z < 1 << 40 for z in m.values())
            for m in masks.values()
        ),
        "trace masks",
    )
    check(
        len(v["loads"]) == 40
        and all(type(n) is int and n % 2 == 0 and 0 <= n <= 640 for n in v["loads"]),
        "suffix counts",
    )
    keys = [f"{j}.{m}" for m in p.MODES for j in (0, 1)]
    check(set(scores) == set(keys), "run keys")
    a = np.array([scores[k] for k in keys])
    check(a.shape == (12, 2, 4) and np.isfinite(a).all(), "probe and answer scores")
    native = masks["native"]["layer"]
    f = v["first"]
    if not native:
        check(f is None, "spurious first divergence")
        return False
    i = (native & -native).bit_length() - 1
    check(
        f["layer"] == i and f["load_l1"] == v["loads"][i] and len(f["zero"]) == 2,
        "onset",
    )
    for x in (f["native"], *f["zero"], f["row"]):
        check(set(x) == STAGES, "trace stages")
        for counts in x.values():
            count, rows, peak = counts
            check(
                0 <= rows <= p.N * 8
                and rows <= count
                and np.isfinite(peak)
                and peak >= 0
                and (peak == 0) == (count == 0) == (rows == 0),
                "delta",
            )
    same = not any(masks["native"][k] & (1 << i) for k in p.FIELDS[:3])
    check(same == f["equal_routes_and_inputs"], "trace inputs")
    check(
        bool(masks["native"]["expert"] & (1 << i)) == bool(f["native"]["expert"][0]),
        "trace output",
    )
    return bool(
        same
        and f["native"]["expert"][0]
        and (f["native"]["gate"][0] or f["native"]["up"][0])
        and all(not x[k][0] for x in (*f["zero"], f["row"]) for k in STAGES)
    )


def evaluate(rows, y):
    check(len(rows) == 24 and y.shape == (24, 2), "diagnostic scope")
    localized = sum(validate(v) for v in rows)

    def key(v, arm):
        return v["scores"][arm]

    matches = {}
    for name, (a, b) in p.PAIRS.items():
        matches[name] = {
            "all_layers": sum(not any(v["masks"][name].values()) for v in rows),
            "prefix_probe": sum(key(v, a)[0] == key(v, b)[0] for v in rows),
            "end": sum(key(v, a)[1] == key(v, b)[1] for v in rows),
            "fields": {
                k: sum(v["masks"][name][k] == 0 for v in rows) for k in p.FIELDS
            },
        }

    def exact(k):
        return matches[k]["all_layers"] == matches[k]["prefix_probe"] == 24

    outcomes = {}
    for mode in p.MODES:
        z = np.array([[key(v, f"{i}.{mode}")[1] for i in (0, 1)] for v in rows])
        if mode == "native":
            ref = z
        outcomes[mode] = {
            "correct": (strength(z, y)["choice"] > 0).sum(0).tolist(),
            "different_from_native": np.any(z != ref, axis=2).sum(0).tolist(),
            "top_set_changes": np.any(
                (z == z.max(2, keepdims=True)) != (ref == ref.max(2, keepdims=True)),
                axis=2,
            )
            .sum(0)
            .tolist(),
        }
    required = [f"{j}.{m}" for j in (0, 1) for m in ("zero", "swap", "back")]
    decision = {
        "first_projection": localized == 24,
        "counts": all(v["first"] is not None for v in rows)
        and all(
            exact(k) and (k.endswith("swap") or matches[k]["end"] == 24)
            for k in required
        ),
        "split": exact("split"),
        "fixed": exact("fixed"),
        "eligible": exact("fixed") and min(outcomes["fixed"]["correct"]) >= 18,
    }
    first = [v["first"] for v in rows if v["first"] is not None]
    return {
        "localized": localized,
        "onsets": dict(Counter(str(v["layer"]) for v in first)),
        "equal_load_at_onset": sum(v["load_l1"] == 0 for v in first),
        "matches": matches,
        "answers": outcomes,
        "decision": decision,
    }


def main(root):
    original = p.old.generate(p.SEED)
    y = np.array([r["prompt_gold"] for r in original]).reshape(48, 16)[:24, :2]
    rows = [None] * 24
    hashes = []
    for j in range(3):
        src = root / "bank-221" / f"probe-{j}.json"
        obj = preflight.read(src)
        hashes.append(lab_plan.digest(obj))
        prev = preflight.read(p.old.ROOT / "hinge-219a" / f"base-{j}.json")
        check(
            obj["protocol"] == lab_plan.digest(p.RULES)
            and obj["job"] == j
            and obj["blocks"] == list(range(j, 24, 3)),
            "shard",
        )
        for k, case in zip(obj["blocks"], obj["results"], strict=True):
            ref = prev["results"][k // 3]["solo"]["scores"]
            check(
                all(case["scores"][f"{i}.native"][1] == ref[str(i)] for i in range(2)),
                "prior native replay",
            )
            rows[k] = case
    return {"protocol": lab_plan.digest(p.RULES), "files": hashes, **evaluate(rows, y)}


if __name__ == "__main__":
    print(json.dumps(main(ROOT), indent=2, allow_nan=False))
