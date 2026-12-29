"""Verify sample identities and every end-state replay before interpreting edits."""

import json

import numpy as np

from experiments.cale import duet_plan as p
from experiments.cale import duet_route, lab_plan, limb_data, preflight
from experiments.cale.causal_stats import check


def load(root, phase):
    check(phase in ("base", "edit"), "phase")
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
                and raw["blocks"] == ids,
                "identity",
            )
            for k, r in zip(ids, raw["results"], strict=True):
                check(
                    len(r["prefix"]) == 4
                    and all(type(i) is int and 0 <= i < 1 << 40 for i in r["prefix"]),
                    "prefix masks",
                )
                names = p.INPUTS if phase == "base" else p.ARMS
                check(set(r["scores"]) == set(names), "arms")
                z = np.array(list(r["scores"].values()))
                check(z.shape == (len(names), 4) and np.isfinite(z).all(), "scores")
                rows[k] = r
        out[seed] = rows
    return out, hashes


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
    z = {k: np.array([r["scores"][k] for r in rows]) for k in rows[0]["scores"]}
    return rows, y, z


def inputs():
    data = preflight.read(p.ROOT / "duet-inputs.json")
    check(
        lab_plan.digest(data)
        == "e8df625bada49c0c6f33bbb467190763bc594492761952fca207d49d18d43e18",
        "signature",
    )
    return data


def replay(r, prior):
    z = r["scores"]
    check(
        r["prefix"] == prior["prefix"] == [0] * 4
        and all(z[k] == prior["scores"][k] for k in p.INPUTS),
        "native replay",
    )
    for prefix in ("", "second."):
        for key in ("l", "u1"):
            check(z[prefix + key] == z[prefix + "undo." + key], "undo")


def main(root):
    probe = duet_route.main(root)
    check(lab_plan.digest(probe) == p.PROBE and probe["eligible"], "prior sweep")
    data, hashes = load(root, "base")
    groups = {g: limb_data.grade(*group(data, g)) for g in p.COHORTS}
    return {
        "hashes": hashes,
        "eligible": all(v["pass"] for v in groups.values()),
        "groups": groups,
    }


if __name__ == "__main__":
    print(json.dumps(main(p.ROOT), indent=2, allow_nan=False))
