"""Separate source and reader effects on a held-out stream-four test."""

import json

import numpy as np

from experiments.cale import pivot_crossbar as p
from experiments.cale import pivot_mixer_report as m
from experiments.cale import preflight, trio_stats
from experiments.cale.causal_stats import check

r = m.r
SCORES = (
    "base",
    "joint",
    "value",
    "plus",
    "minus",
    *(f"{i}{j}" for i in range(4) for j in range(4)),
    *(f"omit{i}" for i in range(4)),
    *(k + s for k in p.EDITS for s in ("0", "1")),
)


def validate(row):
    check(set(row) == set(m.ARMS), "sides")
    for arm in row.values():
        scores = arm["scores"]
        check(set(scores) == set(SCORES), "full crossing")
        source = r.numbers(arm["length"], (64, 4))
        check(source.min() >= 0, "source length")
        geo = r.numbers(arm["geometry"], (64, 6))
        m.perp.geometry(geo)
        for rec in scores.values():
            r.screen.validate(rec)
        for k in ("33", "plus", "minus"):
            for field, values in scores[k].items():
                z = geo[:, 0] == 0
                check(
                    np.array_equal(
                        np.array(values)[z], np.array(scores["base"][field])[z]
                    ),
                    "stationary",
                )


def load(root):
    hashes = {}
    ref = r.screen.raw.read(root / "pivot-mixer.json", hashes)
    check(
        hashes.pop(root.name + "/pivot-mixer.json") == p.PRIOR
        and ref["verdict"]["path"]
        and ref["verdict"]["weight"]
        and preflight.read(root / "pivot-crossbar-inputs.json") == p.spec(),
        "selection",
    )
    hashes["pivot-mixer.json"] = p.PRIOR
    jobs = []
    for j in range(3):
        key = f"pivot-395/mixer-{j}.json"
        prev = r.screen.raw.read(root / key, hashes)
        job = r.screen.raw.read(root / f"pivot-396/crossbar-{j}.json", hashes)
        check(
            hashes[key] == ref["hashes"][key]
            and job["job"] == j
            and job["spec"] == p.spec()
            and job["prior"] == p.PRIOR
            and len(job["rows"]) == 8
            and r.digest(job["tokens"])
            and job["tokens"] not in prev["cohorts"].values()
            and all(
                job[k] == prev[k]
                for k in (
                    "source",
                    "mixer",
                    "weights",
                    "undo_layers",
                    "permutation_layers",
                )
            ),
            "provenance",
        )
        if jobs:
            check(job["edits"] == jobs[0]["edits"], "edits")
        m.parameters(job["edits"])
        for row in job["rows"]:
            validate(row)
        jobs.append(job)
    check(len({job["tokens"] for job in jobs}) == 3, "distinct jobs")
    return [job["rows"] for job in jobs], hashes, jobs[0]["edits"]


def cell(jobs, panel, frame):
    index = 4 * panel + p.FRAMES.index(frame)
    words = p.pairs()[96 * panel : 96 * (panel + 1)]
    letters = p.PANELS[panel]
    data = {}
    arms = {}
    for name in m.ARMS:
        rows = [job[index][name] for job in jobs]
        geom = m.perp.geometry(np.concatenate([row["geometry"] for row in rows]))
        data[name] = {
            k: m.b.measurements(
                [row["scores"][k] for row in rows],
                words,
                frame.endswith("first"),
                letters,
            )
            for k in SCORES
        }
        lengths = (
            np.array([row["length"] for row in rows])
            .reshape(3, 32, 2, 4)
            .transpose(1, 0, 2, 3)
            .reshape(96, 2, 4)
        )
        flip = [x[-1] != "J" for x, _ in words]
        lengths[flip] = lengths[flip, ::-1]
        scores = {}
        for k, values in data[name].items():
            scores[k] = {}
            for j, letter in enumerate(letters):
                lead = values["lead"][:, j]
                scores[k][letter] = {
                    "lead": float(lead.mean()),
                    "diff": float(values["diff"][:, j].mean()),
                    "wins": int((lead > 0).sum()),
                    "ties": int((lead == 0).sum()),
                }
        arms[name] = {
            "geometry": geom,
            "mean_length": lengths[:, 0].mean(0).tolist(),
            "scores": scores,
        }
    native = data["0.insert"]["base"]["lead"].reshape(4, 24, 2)
    wins = (native > 0).sum(1)
    means = native.mean(1)
    return {
        "eligible": bool(
            wins.sum(0).min() >= 80 and wins.min() >= 17 and means.min() > 0
        ),
        "wins": wins.tolist(),
        "means": means.tolist(),
        "arms": arms,
    }, data


def effects(data, name, metric):
    sign = 1 if name.endswith("insert") else -1

    def get(k):
        return data[name][k][metric][:, 0]

    v = {k: sign * (get("base") - get(k)) for k in SCORES if not k.startswith(p.EDITS)}
    for edit in p.EDITS:
        v[edit] = sign * (get(edit + "0") - get(edit + "1"))
    return v


def contrasts(last, first, name):
    terms = {}

    def add(key, v):
        check(key not in terms, "unique")
        terms[key] = (v, 0)

    for metric in ("lead", "diff"):
        a = effects(last, name, metric)
        c = effects(first, name, metric)
        for k in ("base", "plus", "minus"):
            own = a["33"] - a[k]
            add(f"diagonal.{metric}.{k}", own)
            if metric == "diff":
                add("diagonal.cue." + k, own - (c["33"] - c[k]))
        for i in range(3):
            add(f"rank.{metric}.only.{i}", a["33"] - a[f"{i}{i}"])
            add(f"rank.{metric}.last.{i}", a[f"omit{i}"] - a["omit3"])
            for j in range(4):
                add(f"inlet.{j}.{metric}.{i}", a[f"3{j}"] - a[f"{i}{j}"])
                add(f"reader.{j}.{metric}.{i}", a[f"{j}3"] - a[f"{j}{i}"])
        add(f"combined.{metric}", a["33"] - a["omit3"])
        for k in ("33", "left", "right"):
            add(f"weight.{metric}.{k}", a[k] - a["zero"])
    check(len(terms) == 77, "contrast count")
    return {name + "." + k + ".margin": v for k, v in terms.items()}


def analyze(last, first):
    terms = {}
    strict = {}
    for name in m.ARMS:
        terms.update(contrasts(last[1], first[1], name))
        data = last[1][name]
        x, y = (data[k]["lead"][:, 0] > 0 for k in ("base", "33"))
        result = m.duet.sign(x, y) if name.endswith("insert") else m.duet.sign(y, x)
        result["pass"] = result["p"] < 0.025 / p.FAMILY
        strict[name] = result
    comparisons = trio_stats.evaluate(terms, family=p.FAMILY)
    eligible = first[0]["eligible"] and last[0]["eligible"]
    tests = {}
    for name in m.ARMS:
        verdict = {}
        for k, n in (
            ("diagonal", 9),
            ("rank", 12),
            ("inlet", 24),
            ("reader", 24),
            ("inlet.3", 6),
            ("reader.3", 6),
            ("combined", 2),
            ("weight", 6),
        ):
            rows = [
                v["pass"]
                for label, v in comparisons.items()
                if label.startswith(name + "." + k + ".")
            ]
            check(len(rows) == n, "scope")
            verdict[k] = eligible and all(rows)
        geo = all(z[0]["arms"][name]["geometry"]["valid"] for z in (first, last))
        verdict["diagonal"] &= geo
        verdict.update(
            eligible=eligible,
            geometry=geo,
            path=verdict["diagonal"] and verdict["rank"],
            strict=eligible and strict[name]["pass"],
        )
        tests[name] = verdict
    return {
        "comparisons": comparisons,
        "strict": strict,
        "tests": tests,
        "verdict": m.aggregate(list(tests.values())),
    }


def main(root=p.ROOT):
    jobs, hashes, edits = load(root)
    cells = {}
    verdicts = []
    total = 0
    for i, panel in enumerate(p.PANELS):
        for phrase in ("copy", "report"):
            first = cell(jobs, i, phrase + "_first")
            last = cell(jobs, i, phrase + "_last")
            test = analyze(last, first)
            total += len(test["comparisons"]) + len(test["strict"])
            key = panel + "." + phrase
            cells[key + "_first"] = first[0]
            cells[key + "_last"] = dict(last[0], **test)
            verdicts.append(test["verdict"])
    check(total == 1248 <= p.FAMILY, "budget")
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "tests": total,
        "edits": edits,
        "cells": cells,
        "verdict": m.aggregate(verdicts),
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
