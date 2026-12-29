"""Summarize held-aside calibration lists without promoting them to validation."""

import json
from pathlib import Path

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import spacing_inputs as s
from experiments.cale.causal_stats import check
from experiments.cale.recombine_data import strength


def report(folder=Path(__file__).parent / "spacing-pilot"):
    rows = s.pilot()
    saved = {}
    hashes = []
    info = None
    for job in range(3):
        raw = preflight.read(folder / f"plain-{job}.json")
        if info is None:
            info = raw["input"]
        check(
            raw["input"] == info
            and info["lengths"] == [94, 95]
            and raw["rules"] == lab_plan.digest(s.PILOT)
            and raw["rows"] == lab_plan.digest(rows)
            and raw["seed"] == s.PILOT["seed"],
            "pilot identity",
        )
        check(
            set(raw["scores"]) == {r["id"] for r in rows if r["block"] % 3 == job},
            "missing pilot",
        )
        hashes.append(lab_plan.digest(raw))
        saved.update(raw["scores"])
    check(len(rows) == len(saved) == 3456, "size")
    y = np.array([r["prompt_gold"] for r in rows])
    z = np.array([saved[r["id"]] for r in rows])
    perf = strength(z, y)
    ok = perf["win"] == y
    labels = np.array([r["order"][:2] for r in rows])
    results = {}
    for mask in s.PILOT["masks"]:
        ix = np.array([r["mask"] == mask for r in rows])
        sub = {
            k: int(ok[ix & (labels == k)].sum()) for k in sorted(set(labels.tolist()))
        }
        check(
            len(sub) == 6 and all((ix & (labels == k)).sum() == 96 for k in sub),
            "unbalanced",
        )
        results[str(mask)] = {
            "n": int(ix.sum()),
            "right": int(ok[ix].sum()),
            "ties": int((perf["win"][ix] == 4).sum()),
            "by_pair": sub,
            "mean_margin": float(perf["margin"][ix].mean()),
            "pass": bool(ok[ix].mean() >= 0.85 and min(sub.values()) >= 72),
        }
    return {
        "plan": s.PILOT,
        "files": hashes,
        "input": info,
        "by_form": results,
        "pass": all(v["pass"] for v in results.values()),
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
