"""Audit all receiver backgrounds and signed interaction criteria on new lists."""

import json

import numpy as np

from experiments.cale import lab_plan, trio_stats
from experiments.cale import pivot_factor as p
from experiments.cale import pivot_relay_report as rr
from experiments.cale.causal_stats import check


def load(root, spec=p, key="factor"):
    records = [None] * 192
    inputs = spec.panels()
    hashes = {}
    for j in range(3):
        obj = rr.r.read(root / ("pivot-" + spec.GROUPS[0]) / f"{key}-{j}.json", hashes)
        meta = p.metadata_for(j, key, spec.PLAN, inputs)
        check(
            all(obj[k] == v for k, v in meta.items())
            and len(obj["scores"]) == 64
            and (obj["hooks"], obj["paired"], obj["recovery"]) == (8, 8, 13),
            "experiment identity",
        )
        records[j::3] = obj["scores"]
    return [
        rr.decode(words, records[i * 96 : (i + 1) * 96], spec.ARMS, spec.REPLAYS)
        for i, words in enumerate(inputs)
    ], hashes


def reference(x, terms):
    gate = rr.g.grade_pair({k: v[:, None, :] for k, v in x["clean"].items()}, 0)
    tests = trio_stats.evaluate(terms)
    verdict = {k: rr.passed(gate, tests, k) for k in ("prefix", "post27", "later")}
    verdict["post27"] &= verdict["prefix"]
    verdict["later"] &= verdict["post27"]
    return {"gate": gate, "tests": tests, "verdict": verdict, "scores": rr.summarize(x)}


def breakdown(x, site, bg):
    cells = p.cells(site, bg)
    rows = {}
    for key, field in p.METRICS.items():
        means = np.array([x[tag][field].mean(0) for tag in cells])
        effects = p.effects(x, site, bg, field)
        rows[key] = {
            "cells": means.tolist(),
            "L": (effects["L"].mean(0) / 2).tolist(),
            "F": (effects["F"].mean(0) / 2).tolist(),
            "interaction": effects["interaction"].mean(0).tolist(),
        }
    # Preserve the full joint truth table to distinguish redundancy from heterogeneity.
    code = sum(x[t]["other"] * 2 ** (3 - j) for j, t in enumerate(cells))
    rows["patterns"] = {f"{i:04b}": (code == i).sum(0).tolist() for i in range(16)}
    return rows


def grade(x):
    out = reference(x, p.terms(x))
    tests = out["tests"]
    v = out["verdict"]
    v["tail"] = v["later"] and rr.passed(out["gate"], tests, "tail")
    effects = {}
    for label in (
        "L",
        "F",
        "positive",
        "negative",
        "specific_positive",
        "specific_negative",
    ):
        passed = {}
        for bg in ("add", "cut"):
            passed[bg] = []
            for t in range(2):
                keys = [k for k in tests if k.startswith(f"{label}.{bg}.{t}.")]
                check(
                    len(keys) == (2 if label.startswith("specific") else 3),
                    "missing metric",
                )
                ok = v["tail"] and all(tests[k]["pass"] for k in keys)
                if label.startswith("specific"):
                    ok &= effects[label.removeprefix("specific_")][bg][t]
                passed[bg].append(ok)
        effects[label] = passed
        v[label] = all(all(pair) for pair in passed.values())
    out["subgroups"] = effects
    out["factors"] = {
        site: {bg: breakdown(x, site, bg) for bg in ("add", "cut")} for site in p.SITES
    }
    return out


def assemble(groups, hashes, plan):
    return {
        "plan": lab_plan.digest(plan),
        "hashes": hashes,
        "cohorts": groups,
        "both": {
            k: all(v["verdict"][k] for v in groups.values())
            for k in next(iter(groups.values()))["verdict"]
        },
    }


def main(root=p.ROOT):
    data, hashes = load(root)
    groups = {g: grade(x) for g, x in zip(p.GROUPS, data, strict=True)}
    out = assemble(groups, hashes, p.PLAN)
    out["replicated_subgroups"] = {
        k: {
            bg: [all(z["subgroups"][k][bg][i] for z in groups.values()) for i in (0, 1)]
            for bg in ("add", "cut")
        }
        for k in groups["269"]["subgroups"]
    }
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
