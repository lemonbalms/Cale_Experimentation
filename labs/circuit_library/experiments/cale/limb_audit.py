"""Audit both sources against recorded choices and test operand locality."""

import json

import numpy as np

from experiments.cale import atlas_plan as old
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check


def validate(item, prior):
    z = item["scores"]
    check(
        z["m0"] == z["l"] == prior["l"]
        and z["m31"] == z["direct.add"] == prior["direct.add"],
        "replay",
    )
    d = item["changed"]
    check(
        set(d) == set("ragehz") and d["r"] == [0, 1, 0] and d["g"][2] == 0,
        "input support",
    )
    for v in d.values():
        check(
            len(v) == 3 and v[0] == 0 and v[1] in (0, 1) and 0 <= v[2] <= 38, "support"
        )
    return d


def main(root):
    records = []
    hashes = {}
    for j in range(3):
        file = f"limb-227/probe-{j}.json"
        raw = preflight.read(root / file)
        parent = f"atlas-225a/replay-{j}.json"
        prior = preflight.read(old.ROOT / parent)
        check(
            raw["panel"] == prior["seed"] == 280421
            and raw["job"] == j
            and raw["blocks"] == prior["blocks"] == list(range(j, 48, 3))
            and raw["reference"]
            == lab_plan.digest(prior)
            == preflight.read(old.ROOT / "atlas-replay.json")["hashes"][parent],
            "source",
        )
        hashes[file] = lab_plan.digest(raw)
        records.extend(
            validate(item, base)
            for item, base in zip(raw["results"], prior["scores"], strict=True)
        )
    check(len(records) == 48, "records")
    summary = {}
    for tag in "ragehz":
        a = np.array([r[tag] for r in records])
        summary[tag] = {
            "lists": (a > 0).sum(0).tolist(),
            "min": a.min(0).tolist(),
            "max": a.max(0).tolist(),
        }
    return {
        "hashes": hashes,
        "lists": len(records),
        "summary": summary,
        "eligible": True,
    }


if __name__ == "__main__":
    print(json.dumps(main(old.ROOT), indent=2, allow_nan=False))
