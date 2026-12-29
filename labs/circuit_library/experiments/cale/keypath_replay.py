"""241. Check every previous score with independently obtained per-prefix projections."""

import json
from itertools import product

from experiments.cale import lab_plan, preflight
from experiments.cale import trio_context as old
from experiments.cale.causal_stats import check

ROOT = old.p.ROOT
PANELS = {s: "keypath-241" + tag for s, tag in zip(old.PANELS, "abcd", strict=True)}
PATHS = {"".join(v): v for v in product("0b", "0b", "0kvb")}
PATHS["undo"] = ("undo",) * 3
RULES = {
    "reference": "7dccc9d5cd31bd062449d38baffafaa7a6612e945a90da3c67ec48e3c6c18468",
    "design": "All 192 lists from study 240. At 27,31,35 run the donor position in each receiving suffix to obtain fresh keys/values for that prefix. Compare to reuse across suffixes. Keep the original layer input clamp for site comparisons. Restore U immediately after every projection edit, verify suffix identity and both undo trajectories. Require all four scores for all 78 labels to match exactly.",
    "paths": PATHS,
    "panels": PANELS,
}


def reference(root, seed, job):
    name = f"{old.PANELS[seed]}/context-{job}.json"
    report = preflight.read(ROOT / "trio-context.json")
    data = preflight.read(root / name)
    check(
        lab_plan.digest(report) == RULES["reference"]
        and lab_plan.digest(data) == report["hashes"][name]
        and data["seed"] == seed
        and data["job"] == job
        and data["blocks"] == list(range(job, 48, 3)),
        "reference",
    )
    return data


def validate(row, ref):
    check(
        row["rules"] == lab_plan.digest(RULES)
        and row["source"] == lab_plan.digest(ref)
        and all(row[k] == ref[k] for k in ("seed", "job", "blocks"))
        and len(row["scores"]) == len(ref["scores"]) == 16,
        "replay identity",
    )
    for z, prior in zip(row["scores"], ref["scores"], strict=True):
        check(set(z) == set(old.KEYS) and z == prior, "240 scores")


def main(root):
    check(lab_plan.digest(old.main(root)) == RULES["reference"], "previous grid")
    hashes = {}
    for seed, group in PANELS.items():
        for job in range(3):
            key = f"{group}/probe-{job}.json"
            raw = preflight.read(root / key)
            validate(raw, reference(root, seed, job))
            hashes[key] = lab_plan.digest(raw)
    return {
        "rules": lab_plan.digest(RULES),
        "hashes": hashes,
        "scores": len(hashes) * 16 * len(old.KEYS) * 4,
    }


if __name__ == "__main__":
    print(json.dumps(main(ROOT), indent=2))
