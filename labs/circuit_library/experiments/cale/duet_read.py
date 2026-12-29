"""234. Prespecified exploratory reuse of the first 24 lists per cohort."""

import json
from itertools import product

import numpy as np

from experiments.cale import duet_plan as p
from experiments.cale import lab_plan, limb_report, preflight
from experiments.cale.causal_stats import check

PANELS = {280446: "duet-234a", 280450: "duet-234b"}
# X is L, Y is R-only. Each pass starts on X and imports from Y. Each cut is reversed.
MASKS = ("0", "k", "v", "b")
DESTINATIONS = {
    "digits": (57, 58),
    "rest": tuple(i for i in range(56, 94) if i not in (57, 58)),
    "last": (93,),
    "earlier": tuple(range(56, 93)),
    "all": tuple(range(56, 94)),
}
PATHS = {a + b: (a, b) for a, b in product(MASKS, repeat=2)}
for name in DESTINATIONS:
    PATHS[name] = (name, name)
PATHS["undo"] = ("undo", "undo")
DIRECTIONS = ("pass", "cut")
KEYS = tuple(f"{mode}.{k}" for mode in DIRECTIONS for k in PATHS)
EXPECT = {"pass.00": "l", "cut.00": "u1", "pass.undo": "l", "cut.undo": "u1"}
for m in DIRECTIONS:
    EXPECT.update(
        {
            f"{m}.{k}": m + "." + v
            for k, v in (("b0", "27"), ("0b", "31"), ("bb", "pair"), ("all", "pair"))
        }
    )
RULES = {
    "design": "First 24 lists in each new cohort. No selection, no independent confirmation. Use the full 4 by 4 K/V factorial with other U reads off or on. No weight edits.",
    "symbols": "0 unchanged, k key alone, v value alone, b both, first symbol for 27 then 31. At each projection patch only position U in raw k_proj and/or v_proj before head normalization. Hold input U, queries, suffix and later U trajectory on the receiving background except for what has already crossed into the suffix.",
    "controls": "For each incoming trajectory, require K+V transfer and full U input exchange to agree at all positions after U. Restore original K and V before use and compare hidden states, both baselines and four terminal scores. Match single and double switches to actual earlier interventions.",
    "output": "Move o_proj input for selected recipient positions only from that same trajectory with both K and V exchanged. Do this at both layers. Verify all-post-U replacement reconstructs the whole transmitted suffix. This separates destination groups, not individual heads.",
    "panels": PANELS,
    "paths": PATHS,
    "destinations": DESTINATIONS,
    "expect": EXPECT,
    "reference": lab_plan.digest(p.RULES),
}


def reference(root, seed, j):
    path = f"{p.SEEDS[seed]}/edit-{j}.json"
    source = preflight.read(root / path)
    check(
        lab_plan.digest(source)
        == preflight.read(p.ROOT / "duet-report.json")["hashes"][path],
        "edit source",
    )
    return source


def replay(z, old):
    check(set(z) == set(KEYS), "conditions")
    t = np.array(list(z.values()))
    check(t.shape == (len(KEYS), 4) and np.isfinite(t).all(), "scores")
    for k, v in EXPECT.items():
        check(z[k] == old[v], "projection replay " + k)


def inspect(root, seed):
    rows = [None] * 24
    hashes = {}
    for job in range(3):
        source = reference(root, seed, job)
        path = f"{PANELS[seed]}/head-{job}.json"
        trial = preflight.read(root / path)
        hashes[path] = lab_plan.digest(trial)
        ids = list(range(job, 24, 3))
        check(
            trial["blocks"] == ids
            and trial["job"] == job
            and trial["seed"] == seed
            and trial["source"] == lab_plan.digest(source)
            and trial["rules"] == lab_plan.digest(RULES),
            "head identity",
        )
        for k, z in zip(ids, trial["scores"], strict=True):
            replay(z, source["results"][source["blocks"].index(k)]["scores"])
            rows[k] = z
    return rows, hashes


def main(root):
    hashes = {}
    groups = {}
    for seed, name in PANELS.items():
        rows, links = inspect(root, seed)
        hashes.update(links)
        y = np.array([v["prompt_gold"] for v in p.generate(seed)]).reshape(48, 4)[:24]
        z = {key: np.asarray([r[key] for r in rows]) for key in KEYS}
        groups[name] = limb_report.describe(z, y)
    return {"hashes": hashes, "rules": lab_plan.digest(RULES), "groups": groups}


if __name__ == "__main__":
    print(json.dumps(main(p.ROOT), indent=2, allow_nan=False))
