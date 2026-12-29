"""Bind each fresh intervention to the exact native scores, calibration and prompt."""

import json

import numpy as np

from experiments.cale import lab_plan, limb_data, preflight, readmap
from experiments.cale import locus_plan as p
from experiments.cale.causal_stats import check

INPUT_HASH = "744d899c4b63d0adb29b89b184ed908b72cab2e23f2a9f47377095931dfee447"
NATIVE_HASH = "8b1d068c882af461cf0639881b9c94de2e097ba16f93a375f1ff01a65bfeef16"


def inputs():
    r = preflight.read(p.ROOT / "locus-inputs.json")
    check(lab_plan.digest(r) == INPUT_HASH, "token manifest")
    return r


def verify_matrix(info, pilot):
    check(info == pilot["basis"], "weight or control changed")


def load(root, phase):
    check(phase in ("base", "edit"), "phase")
    pilot = p.previous()
    out, hashes = {}, {}
    for seed, name in p.SEEDS.items():
        c = inputs()[str(seed)]
        check(c == p.contract(seed, p.generate(seed), c["input"]), "input")
        rows = [None] * 48
        for j in range(3):
            path = f"{name}/{phase}-{j}.json"
            raw = preflight.read(root / path)
            hashes[path] = lab_plan.digest(raw)
            ids = list(range(j, 48, 3))
            check(
                raw["seed"] == seed
                and raw["job"] == j
                and raw["phase"] == phase
                and raw["input"] == lab_plan.digest(c)
                and raw["blocks"] == ids
                and raw["fit"] == p.FIT
                and len(raw["results"]) == 16,
                "identity",
            )
            verify_matrix(raw["basis"], pilot)
            for k, r in zip(ids, raw["results"], strict=True):
                if phase == "base":
                    check(
                        len(r["prefix"]) == 4
                        and all(
                            type(i) is int and 0 <= i < 1 << 40 for i in r["prefix"]
                        ),
                        "prefix masks",
                    )
                    verify_scores(r["scores"], readmap.CONDITIONS)
                rows[k] = r
        out[seed] = rows
    return out, hashes


def verify_scores(z, fields):
    check(set(z) == set(fields), "arms")
    a = np.asarray(list(z.values()))
    check(a.shape == (len(fields), 4) and np.isfinite(a).all(), "scores")


def group(data, g):
    rows = [r for s in p.COHORTS[g] for r in data[s]]
    y = np.array(
        [r["prompt_gold"] for s in p.COHORTS[g] for r in p.generate(s)]
    ).reshape(96, 4)
    check(
        np.array_equal(y[:, 0], y[:, 3])
        and np.array_equal(y[:, 1], y[:, 2])
        and np.all(y[:, 0] < y[:, 1]),
        "targets",
    )
    return rows, y


def replay(row, prior):
    w = row["weights"]
    check(set(w) == set(p.WEIGHTS), "variants")
    for item in w.values():
        verify_scores(item, readmap.CONDITIONS)
    check(
        prior["prefix"] == [0] * 4
        and w["clean"] == prior["scores"] == w["restore"] == w["undo_all"]
        and w["swap_all"] == w["erase.all"],
        "matrix replay",
    )
    check(set(row["paths"]) == set(row["diagnostics"]) == set(p.MODES), "directions")
    for mode, scores in row["paths"].items():
        verify_scores(scores, p.PATHS)
        check(
            scores["both"] == scores["full"] and scores["undo"] == scores["value"],
            "component replay",
        )
        diag = row["diagnostics"][mode]
        check(set(diag) == set(p.COMPONENTS), "diagnostics")
        for obj in diag.values():
            z = np.asarray(obj["controls"])
            check(
                np.isfinite(obj["magnitude"])
                and obj["magnitude"] > 0
                and z.shape == (2, 2)
                and np.isfinite(z).all()
                and np.max(abs(z - [1, 0])) < 0.02,
                "matched rotations",
            )


def main(root):
    p.history()
    data, hashes = load(root, "base")
    results = {}
    for g in p.COHORTS:
        rows, y = group(data, g)
        z = {k: np.array([r["scores"][k] for r in rows]) for k in p.INPUTS}
        results[g] = limb_data.grade(rows, y, z)
    return {
        "hashes": hashes,
        "groups": results,
        "eligible": all(v["pass"] for v in results.values()),
        "rules": lab_plan.digest(p.RULES),
        "inputs": INPUT_HASH,
    }


if __name__ == "__main__":
    print(json.dumps(main(p.ROOT), indent=2, allow_nan=False))
