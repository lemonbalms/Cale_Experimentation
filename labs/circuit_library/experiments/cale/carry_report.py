"""Paired whole-list attribution and independently replayed reversals."""

import json
import sys

import numpy as np

from experiments.cale import carry_data as data
from experiments.cale import carry_plan as p
from experiments.cale import flank_exposure as stats
from experiments.cale import lab_plan, preflight
from experiments.cale import tandem_report as t
from experiments.cale.causal_stats import check

METRICS = ("score", "switch")


def verified():
    obj = preflight.read(p.ROOT / "carry-native.json")
    check(
        obj == data.native() and all(obj[k]["pass"] for k in p.COHORTS),
        "invalid baseline",
    )
    return obj


def metrics(raw, y, layout):
    x = {k: raw[data.names(layout, k)] for k in p.ARMS}
    v = {k: t.r.b.features(z, y) for k, z in x.items()}
    a, b = v["A"], v["both"]
    delta = {k: q["score"] - a["score"] for k, q in v.items()}
    score = {k: abs(z) for k, z in delta.items()}
    switch = {k: (a["choice"] * q["choice"] == -1).astype(float) for k, q in v.items()}
    wins = {k: t.WIN(s) for k, s in x.items()}
    strict = switch["both"] == 1
    results = {
        k: {
            "score": float(score[k].mean()),
            "delta": float(delta[k].mean()),
            "strict": int(switch[k].sum()),
            "any": int((wins["A"] != w).sum()),
            "correct": int(v[k]["truth"].sum()),
            "ties": int(v[k]["ties"].sum()),
            "cells": switch[k].sum(0).astype(int).tolist(),
        }
        for k, w in wins.items()
    }
    events = {
        "strict": int(strict.sum()),
        "correct_to_rival": int((strict & a["truth"]).sum()),
        "rival_to_correct": int((strict & b["truth"]).sum()),
    }
    for k in ("first", "second", "block", "keep", "near", "rescue", "revert"):
        events[k] = {}
        for ref in ("A", "both"):
            match = wins[k] == wins[ref]
            events[k][ref] = {
                "on_strict": int((strict & match).sum()),
                "all": int(match.sum()),
                "scores": int((x[k] == x[ref]).all(-1).sum()),
            }
    events["exclusive"] = bool(
        np.array_equal(x["keep"], x["both"]) and np.array_equal(x["block"], x["A"])
    )
    return {"arms": results, "counts": events}, {"score": score, "switch": switch}


def test(terms):
    obj = {k: stats.term(v) for k, v in terms.items()}
    return {"pass": all(q["pass"] for q in obj.values()), "tests": obj}


def contrasts(e):
    out = {}
    for key in (*p.SITES, "keep"):
        terms = {
            "raw": e[key],
            "n0": e[key] - e[key + ".n0"],
            "n1": e[key] - e[key + ".n1"],
        }
        if key != "keep":
            terms["other"] = e[key] - e["other"]
        out[key] = test(terms)
    out["block"] = test(
        {
            name: e[k] - e["block"]
            for name, k in (
                ("raw", "both"),
                ("n0", "block.n0"),
                ("n1", "block.n1"),
                ("near", "near"),
            )
        }
    )
    out["spill"] = test({"raw": e["block"]})
    out["keep_over_block"] = test({"raw": e["keep"] - e["block"]})
    out["first_over_second"] = test({"raw": e["first"] - e["second"]})
    out["second_over_first"] = test({"raw": e["second"] - e["first"]})
    return out


def one(group, baseline):
    samples = {}
    modes = {}
    for mode in p.MODES:
        print(group, mode, file=sys.stderr, flush=True)
        raw, y, refs = data.gather(group, mode)
        check(
            [q["reference"] for q in refs] == baseline["references"], "changed native"
        )
        stats_by_layout = {}
        samples[mode] = {}
        for layout in data.LAYOUTS:
            events, measure = metrics(raw, y, layout)
            stats_by_layout[layout] = events | {
                "effects": {k: contrasts(e) for k, e in measure.items()}
            }
            samples[mode][layout] = measure
        modes[mode] = {"layouts": stats_by_layout, "refs": refs}
    diff = {
        layout: {
            m: stats.term(
                samples["moved"][layout][m]["both"]
                - samples["aligned"][layout][m]["both"]
            )
            for m in METRICS
        }
        for layout in data.LAYOUTS
    }
    return {"modes": modes, "amplification": diff}


def verdict(groups, layouts):
    result = {
        "amplification": {
            metric: all(
                group["amplification"][l][metric]["pass"]
                for group in groups.values()
                for l in layouts
            )
            for metric in METRICS
        }
    }
    for mode in p.MODES:
        records = [
            g["modes"][mode]["layouts"][l] for g in groups.values() for l in layouts
        ]
        passed = {
            k: {m: all(v["effects"][m][k]["pass"] for v in records) for m in METRICS}
            for k in records[0]["effects"]["score"]
        }
        passed["transmission"] = all(
            all(passed[k].values()) for k in ("both", "keep", "block")
        )
        passed["exclusive"] = all(q["counts"]["exclusive"] for q in records)
        result[mode] = passed
    return result


def build():
    base = verified()
    groups = {k: one(k, base[k]) for k in p.COHORTS}
    return {
        "groups": groups,
        "native": lab_plan.digest(base),
        "rules": lab_plan.digest(p.RULES),
        "primary": verdict(groups, ("live", "fixed")),
        "sensitivity": verdict(groups, ("lock", "lock_fixed")),
    }


if __name__ == "__main__":
    print(json.dumps(build(), allow_nan=False, indent=2))
