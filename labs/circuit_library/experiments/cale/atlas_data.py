"""Audit the same originals and calibration manifests before and after editing."""

import json

import numpy as np

from experiments.cale import atlas_plan as p
from experiments.cale import bank_data, lab_plan, preflight
from experiments.cale.causal_stats import check


def load(root, phase):
    check(phase in ("base", "edit"), "phase")
    frozen = p.inputs()
    out, hashes = {}, {}
    for j, h in frozen["calibration"]["records"].items():
        check(
            lab_plan.digest(preflight.read(root / f"atlas-224/calib-{j}.json")) == h,
            "training record",
        )
    for seed, name in p.SEEDS.items():
        contract = frozen["panels"][str(seed)]
        check(
            p.contract(seed, p.generate(seed), contract["inputs"]) == contract, "inputs"
        )
        rows = [None] * 48
        for job in range(3):
            path = f"{name}/{phase}-{job}.json"
            data = preflight.read(root / path)
            hashes[path] = lab_plan.digest(data)
            blocks = list(range(job, 48, 3))
            check(
                data["job"] == job
                and data["seed"] == seed
                and data["phase"] == phase
                and data["contract"] == lab_plan.digest(contract)
                and data["calibration"] == lab_plan.digest(frozen["calibration"])
                and data["blocks"] == blocks,
                "identity",
            )
            for k, r in zip(blocks, data["results"], strict=True):
                pair = p.PAIRS[k % 6]
                keys = p.keys(pair) if phase == "edit" else set(map(str, p.ROWS))
                checks = set(p.methods(pair)) if phase == "edit" else set()
                check(
                    set(r["scores"]) == keys and set(r["checks"]) == checks, "coverage"
                )
                check(
                    len(r["prefix"]) == len(p.PREFIXES)
                    and all(type(v) is int and 0 <= v < 1 << 40 for v in r["prefix"]),
                    "prefix",
                )
                z = np.array(list(r["scores"].values()))
                check(z.shape == (len(keys), 4) and np.isfinite(z).all(), "logits")
                rows[k] = r
        out[seed] = rows
    return out, hashes


def group(data, g):
    seeds = p.COHORTS[g]
    rows = [r for s in seeds for r in data[s]]
    y = np.array([r["prompt_gold"] for s in seeds for r in p.generate(s)]).reshape(
        96, 16
    )
    check(
        np.array_equal(y[:, 0], y[:, 13])
        and np.array_equal(y[:, 1], y[:, 12])
        and np.array_equal(y[:, 0], y[:, 5])
        and np.array_equal(y[:, 1], y[:, 4])
        and np.all(y[:, 0] != y[:, 1]),
        "targets",
    )
    return rows, y


def main(root):
    data, hashes = load(root, "base")
    groups = {}
    for g in p.COHORTS:
        rows, y = group(data, g)
        z = {str(k): np.array([r["scores"][str(k)] for r in rows]) for k in p.ROWS}
        stats = bank_data.grade(z, y)
        stats["equal_prefixes"] = (
            (np.array([r["prefix"] for r in rows]) == 0).sum(0).tolist()
        )
        stats["passed"] = stats["passed"] and min(stats["equal_prefixes"]) == 96
        groups[g] = stats
    return {
        "hashes": hashes,
        "groups": groups,
        "eligible": all(v["passed"] for v in groups.values()),
    }


if __name__ == "__main__":
    print(json.dumps(main(p.ROOT), indent=2, allow_nan=False))
