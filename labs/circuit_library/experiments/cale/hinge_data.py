"""Authenticate per-list evidence and evaluate the native gate across both cohorts."""

import json
from pathlib import Path

import numpy as np

from experiments.cale import hinge_plan as p
from experiments.cale import lab_plan, preflight, spacing_data
from experiments.cale.causal_stats import check
from experiments.cale.recombine_data import strength


def collect(root, phase):
    contracts = p.inputs()
    all_rows, hashes = {}, {}
    for seed, folder in p.SEEDS.items():
        expected = contracts[str(seed)]
        check(
            expected == p.contract(seed, p.generate(seed), expected["inputs"]),
            "contract",
        )
        rows = [None] * 48
        for j in range(3):
            file = Path(folder) / f"{phase}-{j}.json"
            obj = preflight.read(root / file)
            hashes[str(file)] = lab_plan.digest(obj)
            blocks = list(range(j, 48, 3))
            check(
                obj
                == {
                    "seed": seed,
                    "job": j,
                    "phase": phase,
                    "source": lab_plan.digest(expected),
                    "blocks": blocks,
                    "results": obj["results"],
                },
                "identity",
            )
            for k, r in zip(blocks, obj["results"], strict=True):
                check(set(r) == set(p.MODES) and rows[k] is None, "row")
                for m, v in r.items():
                    names = set(map(str, p.ROWS))
                    if phase == "edit":
                        names.update(
                            p.CORE if m == "batch" else p.SITE + p.PATH + p.AUX
                        )
                    else:
                        check(v["checks"] == {}, "native check")
                    check(
                        set(v) == {"scores", "checks"} and set(v["scores"]) == names,
                        "arm",
                    )
                    z = np.array(list(v["scores"].values()))
                    check(
                        z.shape == (len(names), 4)
                        and z.dtype.kind == "f"
                        and np.isfinite(z).all(),
                        "logits",
                    )
                rows[k] = r
        all_rows[seed] = rows
    return all_rows, hashes


def cohort(rows, g, m):
    seeds = p.COHORTS[g]
    y = np.array([r["prompt_gold"] for s in seeds for r in p.generate(s)]).reshape(
        96, 16
    )
    logs = [r[m] for s in seeds for r in rows[s]]
    z = {k: np.array([r["scores"][k] for r in logs]) for k in logs[0]["scores"]}
    return y, z, [r["checks"] for r in logs]


def grade(y, z):
    right = {}
    terms = {}
    for k in p.ROWS:
        r = strength(z[str(k)], y[:, k])
        right[k] = r["choice"] > 0
        for metric in ("choice", "margin"):
            terms[f"{k}.{metric}"] = r[metric]
    stats = spacing_data.tests(terms)
    count = {str(k): int(v.sum()) for k, v in right.items()}
    joint = {
        f"{a}{b}": int((right[a] & right[b]).sum()) for a, b in ((0, 1), (0, 2), (4, 5))
    }
    return {
        "count": count,
        "joint": joint,
        "tests": stats,
        "passed": min(count.values()) >= 72
        and min(joint.values()) >= 64
        and all(q["pass"] for q in stats.values()),
    }


def native(root):
    rows, hashes = collect(root, "base")
    report = {
        g: {m: grade(*cohort(rows, g, m)[:2]) for m in p.MODES} for g in p.COHORTS
    }
    return {
        "hashes": hashes,
        "groups": report,
        "passed": all(
            group[m]["passed"] for group in report.values() for m in p.MODES[:2]
        ),
    }


if __name__ == "__main__":
    print(json.dumps(native(p.ROOT), indent=2, allow_nan=False))
