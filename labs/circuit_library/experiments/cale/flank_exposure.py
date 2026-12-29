"""Prospective test on 203 of unsigned effects discovered on 202 only."""

import json
import sys

import numpy as np

from experiments.cale import flank_data as data
from experiments.cale import flank_plan as p
from experiments.cale import lab_plan, preflight
from experiments.cale import tandem_report as t
from experiments.cale.causal_stats import check

PLAN = {
    "timing": "After 202 intervention scores, before collecting or reading 203 intervention files locally. Native 203 gate already tested and 203 GPU execution under way. Exploratory in 202. Secondary confirmation in 203; does not replace the original 32-cell tests.",
    "primary": "For g=1 at layer 23, changing only the donor's two earlier, unrelated letters changes the response through the candidate tag positions. Within each fixed receiver compare XOR3 vs XOR7. Predict larger unsigned target-minus-rival score movement and more strict target-to-rival or rival-to-target flips for tags than for n0, n1, other and digits. No tie, third letter or shifted choice from a third letter counts as a strict flip. Secondary endpoint any change including ties. Baseline is identical by construction. A positive result establishes average susceptibility to earlier context, not a preferred direction or an exclusive route.",
    "generalization": "For each of tags, digits and joint at 23 compare to corresponding n0, n1 and other. Test if strict flips increase for tags and joint at 23 vs 19. Compare this increase also to both changes in n0 and n1 and to change in other using absolute control changes. No necessity, mediation or parameter claim. n0 and n1 use the same receiver-dependent signed permutation in both donor arms, preserving both lengths and inter-donor distance. Other changes genuine earlier letters. Prefix-lock sensitivity uses the full rotations and other as in the original plan.",
    "checks": "Require exact g=0 equality across sources in donor states and four logits through actual sites and direction controls. Compare live and fixed as co-required; locked and lock_fixed sensitivity reported. No cases dropped.",
    "unit": "One mean over all 16 masks of g=1 per list. Show each of 16 cell means and count positive. Also require positive means within all 4 consecutive 24-list panels and paired bootstrap lower .025/512 with 100000 PCG64 291953 stratified list draws. No implication that the positive average holds in every individual condition.",
    "main": lab_plan.digest(p.RULES),
}
SIGNATURE = "826f6e1b4500385fc80712d2b8f9f6165ddbd6d0a478c3aebcc5f4ffccdfe38c"


def term(x):
    check(x.shape == (96, 16) and np.isfinite(x).all(), "panel")
    unit = x.mean(1)
    lo = float(np.quantile(t.r.weights() @ unit, t.r.CUTOFF))
    panels = unit.reshape(4, 24).mean(1)
    cells = x.mean(0)
    return {
        "pass": bool(lo > 1e-12 and min(panels) > 0),
        "mean": float(unit.mean()),
        "lower": lo,
        "panels": panels.tolist(),
        "cells": cells.tolist(),
        "positive": int((cells > 0).sum()),
    }


def outcome(x, y, layout, site, arm="live"):
    a, b = [x[t.lookup(d, site, layout, arm)] for d in p.MASKS]
    if site != "other":
        check(np.array_equal(a[:, 0], b[:, 0]), "unexpected g=0 pair")
    f, g = [t.r.b.features(v, y) for v in (a, b)]
    return {
        "score": abs(f["score"] - g["score"])[:, 1],
        "switch": (f["choice"] * g["choice"] == -1)[:, 1].astype(float),
        "any": (t.WIN(a) != t.WIN(b))[:, 1].astype(float),
    }


def analyze(pair):
    output = {}
    for metric in ("score", "switch", "any"):
        entries = {}
        for site in p.SITES:

            def arms(record, site=site, metric=metric):
                return [
                    record[site + "." + k][metric] for k in ("live", "n0", "n1")
                ] + [record["other.live"][metric]]

            early, late = [arms(record) for record in pair]
            obs = {"n0": late[1], "n1": late[2], "other": late[3]}
            if site == "tag":
                obs["digits"] = pair[1]["digits.live"][metric]
            tests = {k: term(late[0] - v) for k, v in obs.items()}
            row = {
                "values": [[float(a.sum()) for a in xs] for xs in (early, late)],
                "contrasts": tests,
                "pass": all(v["pass"] for v in tests.values()),
            }
            if metric == "switch" and site != "digits":
                own = late[0] - early[0]
                row["increase"] = {"raw": term(own)} | {
                    key: term(own - abs(late[i] - early[i]))
                    for i, key in enumerate(("n0", "n1", "other"), 1)
                }
            entries[site] = row
        output[metric] = entries
    output["primary"] = all(output[k]["tag"]["pass"] for k in ("score", "switch"))
    return output


def study(group):
    records = {l: [] for l in t.LAYOUTS}
    digests = {}
    for cut in p.LAYERS:
        x, y, gaps, meta = data.gather(group, cut)
        check(not gaps[:, 0].any(), "source exposure")
        digests[str(cut)] = [s["digest"] for s in meta]
        for layout, values in records.items():
            values.append(
                {
                    site + "." + arm: outcome(x, y, layout, site, arm)
                    for site in (*p.SITES, "other")
                    for arm in (("live",) if site == "other" else ("live", "n0", "n1"))
                }
            )
    out = {k: analyze(v) for k, v in records.items()}
    return {
        "refs": digests,
        "layouts": out,
        "pass": out["live"]["primary"] and out["fixed"]["primary"],
        "sensitive": out["lock"]["primary"] and out["lock_fixed"]["primary"],
    }


if __name__ == "__main__":
    if sys.argv[1:] == ["plan"]:
        for s in p.COHORTS["203"]:
            check(
                not list((p.ROOT / p.SEEDS[s]).glob("trial-*.json")),
                "already opened 203",
            )
        obj = PLAN
    else:
        check(
            PLAN == preflight.read(p.ROOT / "flank-exposure-plan.json")
            and lab_plan.digest(PLAN) == SIGNATURE,
            "unsealed secondary test",
        )
        groups = sys.argv[1:] or p.COHORTS
        obj = {"plan": SIGNATURE, "groups": {g: study(g) for g in groups}}
    print(json.dumps(obj, indent=2, allow_nan=False))
