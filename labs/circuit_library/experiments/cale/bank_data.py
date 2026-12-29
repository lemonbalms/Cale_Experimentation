"""Verify counted prefixes, original choices and transfer inputs separately."""

import json

import numpy as np

from experiments.cale import bank_transfer as p
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check
from experiments.cale.recombine_data import strength
from experiments.cale.spacing_data import tests


def load(root, phase):
    check(phase in ("base", "edit"), "phase")
    out, hashes = {}, {}
    for seed, name in p.SEEDS.items():
        contract = p.inputs()[str(seed)]
        check(
            p.contract(seed, p.generate(seed), contract["inputs"]) == contract, "input"
        )
        rows = [None] * 48
        for j in range(3):
            file = f"{name}/{phase}-{j}.json"
            data = preflight.read(root / file)
            hashes[file] = lab_plan.digest(data)
            blocks = list(range(j, 48, 3))
            check(
                data["job"] == j
                and data["seed"] == seed
                and data["phase"] == phase
                and data["contract"] == lab_plan.digest(contract)
                and data["blocks"] == blocks,
                "identity",
            )
            for k, r in zip(blocks, data["results"], strict=True):
                check(
                    rows[k] is None
                    and len(r["prefix"]) == len(p.PREFIXES)
                    and all(type(x) is int and 0 <= x < 1 << 40 for x in r["prefix"]),
                    "prefix",
                )
                keys = set(map(str, p.ROWS))
                if phase == "edit":
                    keys.update(p.ARMS)
                check(set(r["scores"]) == keys, "arm names")
                a = np.array(list(r["scores"].values()))
                check(a.shape == (len(keys), 4) and np.isfinite(a).all(), "scores")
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
        and np.all(y[:, 0] != y[:, 1]),
        "opposite answers",
    )
    z = {k: np.array([r["scores"][k] for r in rows]) for k in rows[0]["scores"]}
    return rows, y, z


def grade(z, y):
    right = {}
    terms = {}
    for i in p.ROWS:
        s = strength(z[str(i)], y[:, i])
        right[i] = s["choice"] > 0
        for key in ("choice", "margin"):
            terms[f"{i}.{key}"] = s[key]
    counts = {str(i): int(v.sum()) for i, v in right.items()}
    pairs = {f"{a}-{b}": int((right[a] & right[b]).sum()) for a, b in p.JOINT}
    stats = tests(terms)
    return {
        "counts": counts,
        "pairs": pairs,
        "tests": stats,
        "passed": min(counts.values()) >= 72
        and min(pairs.values()) >= 64
        and all(v["pass"] for v in stats.values()),
    }


def contrast(a, b):
    return {
        "scores": int(np.any(a != b, axis=1).sum()),
        "top": int(
            np.any(
                (a == a.max(1, keepdims=True)) != (b == b.max(1, keepdims=True)), axis=1
            ).sum()
        ),
    }


def arithmetic(rows, y, z):
    check(len(rows) == 96, "cohort size")
    masks = np.array([r["masks"] for r in rows])
    check(
        masks.shape == (96, 5, 5)
        and masks.dtype.kind in "iu"
        and 0 <= masks.min()
        and masks.max() < 1 << 40,
        "mask range",
    )
    changed = int((masks[:, 0, 4] != 0).sum())
    names = [f"{i}.{key}" for i in range(2) for key in ("native", "swap", "back")]
    check(all(set(r["grouped"]) == set(names) for r in rows), "run keys")
    scores = {k: np.array([r["grouped"][k] for r in rows]) for k in names}
    check(
        all(v.shape == (96, 2, 4) and np.isfinite(v).all() for v in scores.values()),
        "probe scores",
    )
    out = {}
    for i in (0, 1):
        native = scores[f"{i}.native"]
        swap = scores[f"{i}.swap"]
        back = scores[f"{i}.back"]
        other = scores[f"{1 - i}.native"]
        out[str(i)] = {
            "swap_all_layers": int((masks[:, 1 + 2 * i] == 0).all(1).sum()),
            "restore_all_layers": int((masks[:, 2 + 2 * i] == 0).all(1).sum()),
            "swap_probe": int((swap[:, 0] == other[:, 0]).all(1).sum()),
            "restore_both": int((back == native).all((1, 2)).sum()),
            "swap_vs_native": contrast(swap[:, 1], native[:, 1]),
            "grid_vs_native": contrast(z[str(i)], native[:, 1]),
            "grouped_correct": int(
                (strength(native[:, 1], y[:, i])["choice"] > 0).sum()
            ),
            "swap_correct": int((strength(swap[:, 1], y[:, i])["choice"] > 0).sum()),
        }
    passed = changed == 96 and all(
        v["swap_all_layers"]
        == v["restore_all_layers"]
        == v["swap_probe"]
        == v["restore_both"]
        == 96
        for v in out.values()
    )
    return {"changed": changed, "directions": out, "passed": passed}


def main(root):
    diag = preflight.read(p.ROOT / "bank-audit.json")
    check(
        lab_plan.digest(diag) == p.PROBE and diag["decision"]["eligible"],
        "grid reference",
    )
    data, hashes = load(root, "base")
    groups = {}
    for g in p.COHORTS:
        rows, y, z = group(data, g)
        stats = grade(z, y)
        stats["arithmetic"] = arithmetic(rows, y, z)
        stats["equal_prefixes"] = (
            (np.array([r["prefix"] for r in rows]) == 0).sum(0).tolist()
        )
        stats["passed"] = stats["passed"] and min(stats["equal_prefixes"]) == 96
        groups[g] = stats
    return {
        "hashes": hashes,
        "groups": groups,
        "counts_replicated": all(v["arithmetic"]["passed"] for v in groups.values()),
        "eligible": all(v["passed"] for v in groups.values()),
    }


if __name__ == "__main__":
    print(json.dumps(main(p.ROOT), indent=2, allow_nan=False))
