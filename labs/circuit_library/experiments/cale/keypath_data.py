"""Verify sample identities and every end-state replay before interpreting edits."""

import json

import numpy as np

from experiments.cale import keypath_plan as p
from experiments.cale import keypath_replay as replay241
from experiments.cale import lab_plan, limb_data, preflight
from experiments.cale.causal_stats import check

PROBE = "df8f2a63c9576c57f01a5f6a457cefdcfc3278386017fdb514ad7b9b606a3ae1"


def validated(root):
    probe = replay241.main(root)
    check(
        lab_plan.digest(probe) == PROBE
        and probe == preflight.read(p.ROOT / "keypath-probe.json"),
        "replay digest",
    )
    return probe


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
            check(
                len(raw["results"]) == 16 and raw["previous"] == PROBE,
                "length or replay",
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
    data = preflight.read(p.ROOT / "keypath-inputs.json")
    check(
        lab_plan.digest(data)
        == "f22d91049afb4fbdc35067837f101b122bab6bb1cfcbb21b2183fa9f53ba63f4",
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
        for m, base in (("pass", "l"), ("cut", "u1")):
            end = z[prefix + base]
            key = prefix + m + ".read."
            check(
                end == z[prefix + "undo." + base] == z[key + "000"] == z[key + "undo"],
                "reset",
            )
            if not prefix:
                for pair in p.grid.PAIRS:
                    k = m + ".read." + p.grid.code(m, pair)
                    start = m + "." + pair + "."
                    check(
                        z[start + "base"] == z[k + "0"]
                        and z[start + "35"] == z[k + "b"],
                        "full path",
                    )
            else:
                check(z[key + "bbb"] == z[prefix + m + ".triple"], "placement")


def main(root):
    validated(root)
    raw, hashes = load(root, "base")
    groups = {g: limb_data.grade(*group(raw, g)) for g in p.COHORTS}
    return {
        "hashes": hashes,
        "groups": groups,
        "eligible": all(v["pass"] for v in groups.values()),
        "rules": lab_plan.digest(p.RULES),
        "previous": PROBE,
    }


if __name__ == "__main__":
    print(json.dumps(main(p.ROOT), indent=2, allow_nan=False))
