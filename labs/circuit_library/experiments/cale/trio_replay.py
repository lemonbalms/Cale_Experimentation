"""236. Replay 234's complete K/V grid and all 235 routes on their shared lists."""

import json
from itertools import product

from experiments.cale import duet_extra, duet_read, lab_plan, preflight
from experiments.cale.causal_stats import check

ROOT = duet_read.p.ROOT
PANELS = {280446: "trio-236a", 280450: "trio-236b"}
PATHS = {a + b: a + b for a, b in product("0kvb", repeat=2)} | {"undo": "uu"}
RULES = {
    "panels": PANELS,
    "paths": PATHS,
    "method": "All 48 overlapping lists, repeated. Cache raw projection donors from the two unperturbed trajectories. Require full suffix identity for K+V before resetting the source at each crossing. Recompute all 235 paths. Require all four scores per condition unchanged.",
    "extra": lab_plan.digest(duet_extra.RULES),
    "head": lab_plan.digest(duet_read.RULES),
}


def reference(root, seed, j):
    answers = []
    hashes = {}
    for module, phase, file in (
        (duet_read, "head", "duet-read.json"),
        (duet_extra, "extra", "duet-extra.json"),
    ):
        path = f"{module.PANELS[seed]}/{phase}-{j}.json"
        raw = preflight.read(root / path)
        hashes[path] = lab_plan.digest(raw)
        check(
            hashes[path] == preflight.read(ROOT / file)["hashes"][path]
            and raw["seed"] == seed
            and raw["job"] == j,
            "source",
        )
        answers.append(dict(zip(raw["blocks"], raw["scores"], strict=True)))
    head, extra = answers
    rows = []
    for i in range(j, 24, 3):
        z = {m + "." + k: head[i][m + "." + k] for m in ("pass", "cut") for k in PATHS}
        z.update({"route." + k: extra[i][k] for k in duet_extra.KEYS})
        rows.append(z)
    return rows, hashes


def validate(seed, j, rec, reference):
    scores, sources = reference
    check(
        rec["seed"] == seed
        and rec["job"] == j
        and rec["blocks"] == list(range(j, 24, 3))
        and rec["rules"] == lab_plan.digest(RULES)
        and rec["sources"] == sources,
        "identity",
    )
    check(
        rec["scores"] == scores
        and len(scores) == 8
        and all(
            len(z) == 2 * len(PATHS) + len(duet_extra.KEYS)
            and all(len(v) == 4 for v in z.values())
            for z in scores
        ),
        "history replay",
    )


def main(root):
    hashes = {}
    for seed, panel in PANELS.items():
        for j in range(3):
            path = f"{panel}/probe-{j}.json"
            rec = preflight.read(root / path)
            validate(seed, j, rec, reference(root, seed, j))
            hashes[path] = lab_plan.digest(rec)
    n = 2 * len(PATHS) + len(duet_extra.KEYS)
    return {
        "rules": lab_plan.digest(RULES),
        "lists": 48,
        "arms": n,
        "scores": 48 * 4 * n,
        "hashes": hashes,
    }


if __name__ == "__main__":
    print(json.dumps(main(ROOT), indent=2, allow_nan=False))
