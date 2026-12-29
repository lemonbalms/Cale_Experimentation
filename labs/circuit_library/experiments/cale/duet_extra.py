"""235. Post hoc localization of the residual effect with both main routes shut."""

import json

import numpy as np

from experiments.cale import duet_plan as p
from experiments.cale import duet_read as read
from experiments.cale import lab_plan, limb_report, preflight
from experiments.cale.causal_stats import check
from experiments.cale.recombine_data import strength

PANELS = {
    seed: "duet-235" + suffix for seed, suffix in zip(p.SEEDS, "abcd", strict=True)
}
OTHERS = tuple(i for i in p.route.LAYERS if i not in p.TARGET)
REPLAY = ("l", "u1", "cut.pair", "pass.pair", "pass.35", "pass.later")
PATHS = {k: p.PRIMARY[k] for k in REPLAY}
PATHS.update({f"drop.{i}": p.route.select([*p.TARGET, i], "0", "1") for i in OTHERS})
PATHS["pass.three"] = p.route.select([*p.TARGET, 35])
PATHS["drop.four"] = p.route.select([*p.TARGET, 35, 39], "0", "1")
KEYS = (*PATHS, *p.UNDO)
RULES = {
    "reason": "After seeing both 232 and 233, joint closure retained 37 and 32 new labels. Study 230 suggested 35 might also carry U information. Study 235 is exploratory and reuses all 192 lists. No new confirmation or threshold.",
    "design": "Keep 27 and 31 shut. Drop one of the other 13 U exposures at a time. Assess all lists and the subset with old on L, new on u1 and still new when both routes are shut. Report lost and gained separately. Compare 35 alone, opening 27+31+35 and closing 27+31+35+39.",
    "restoration": "Replay six measured routes, including the joint cuts in each list. Undo both endpoints, verify all four scores. Shared histories use a common partial schedule until their first differing exposure.",
    "scope": "First slot only. Search across 13 layers after seeing two-route results. No formal statistical claim on this data.",
    "panels": PANELS,
    "paths": PATHS,
    "previous": lab_plan.digest(p.RULES),
}


def replay(z, old):
    check(set(z) == set(KEYS), "arm inventory")
    v = np.array(list(z.values()))
    check(v.shape == (len(KEYS), 4) and np.isfinite(v).all(), "invalid score")
    for k in (*REPLAY, *p.UNDO):
        check(z[k] == old[k], "reference route " + k)


def inspect(root, seed):
    rows = [None] * 48
    hashes = {}
    for job in range(3):
        src = read.reference(root, seed, job)
        path = f"{PANELS[seed]}/extra-{job}.json"
        raw = preflight.read(root / path)
        hashes[path] = lab_plan.digest(raw)
        ids = list(range(job, 48, 3))
        check(
            raw["blocks"] == ids == src["blocks"]
            and raw["seed"] == seed
            and raw["job"] == job
            and raw["rules"] == lab_plan.digest(RULES)
            and raw["source"] == lab_plan.digest(src),
            "run link",
        )
        for i, z, old in zip(ids, raw["scores"], src["results"], strict=True):
            replay(z, old["scores"])
            rows[i] = z
    return rows, hashes


def profile(z, y):
    def win(k, t=1):
        return strength(z[k], y[:, t])["choice"] > 0

    base = win("cut.pair")
    bypass = base & win("l", 0) & win("u1")
    result = {}
    for k in PATHS:
        w = win(k)
        result[k] = {
            "lost": int((base & ~w).sum()),
            "gained": int((~base & w).sum()),
            "still_new": int((bypass & w).sum()),
            "back_to_old": int((bypass & win(k, 0)).sum()),
            "neither": int((bypass & ~w & ~win(k, 0)).sum()),
        }
    return {
        "n": int(bypass.sum()),
        "changes": result,
        "counts": limb_report.describe(z, y),
    }


def main(root):
    groups = {}
    hashes = {}
    for g, seeds in p.COHORTS.items():
        rows = []
        for s in seeds:
            r, h = inspect(root, s)
            hashes.update(h)
            rows.extend(r)
        y = np.array([v["prompt_gold"] for s in seeds for v in p.generate(s)]).reshape(
            96, 4
        )
        groups[g] = profile({k: np.array([row[k] for row in rows]) for k in KEYS}, y)
        check(
            groups[g]["n"]
            == preflight.read(root / "duet-report.json")["groups"][g]["first"]["all"][
                "bypass"
            ],
            "subset link",
        )
    return {"hashes": hashes, "rules": lab_plan.digest(RULES), "groups": groups}


if __name__ == "__main__":
    print(json.dumps(main(p.ROOT), indent=2, allow_nan=False))
