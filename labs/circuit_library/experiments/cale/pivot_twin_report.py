"""Repeat all 401 decisions before scoring the frozen input decomposition."""

import json

import numpy as np

from experiments.cale import pivot_cube_report as old
from experiments.cale import pivot_twin as p
from experiments.cale import preflight, trio_stats
from experiments.cale.causal_stats import check

r, m = old.r, old.m
EXTRA = {k + "." + mode for k in p.EDITS for mode in p.prev.MODES}


def validate(row, donor):
    check(set(row["scores"]).issuperset(EXTRA), "extra interventions")
    for key in EXTRA:
        r.screen.validate(row["scores"][key])
    # The pair analysis reimplements the selected head rotations. Check the
    # recorded effects as well as the displacement on each individual input.
    if p.SITE == "head":
        check(row["control"] == row["geometry"], "replicated control geometry")
        for name, original in (("positive", "plus"), ("negative", "minus")):
            for mode in p.prev.MODES:
                check(
                    row["scores"][name + "." + mode]
                    == row["scores"][original + "." + mode],
                    "replicated control scores",
                )
    x = old.geometry(row["control"])
    y = r.numbers(row["split"], (64, 9))
    z = r.numbers(donor["split"], (64, 9))
    check(
        (y[:, :2] >= 0).all()
        and (y[:, 3:] >= 0).all()
        and abs(y[:, 2]).max() <= 1 + 1e-8,
        "component lengths",
    )
    check(
        np.array_equal(x[:, 0], np.array(donor["control"])[:, 0])
        and np.array_equal(x[:, [1, 3]], y[:, 7:])
        and np.array_equal(y[:, [0, 1, 2]], z[:, [1, 0, 2]])
        and np.array_equal(y[::2, :3], y[1::2, :3]),
        "pair reciprocity",
    )


def rerun(row):
    return {**row, "scores": {k: v for k, v in row["scores"].items() if k not in EXTRA}}


def load(root):
    hashes = {}
    ref = r.screen.raw.read(root / "pivot-cube.json", hashes)
    check(
        hashes.pop(root.name + "/pivot-cube.json") == p.PRIOR
        and preflight.read(root / "pivot-twin-inputs.json") == p.spec()
        and ref["selection"] == old.selection(ref["cells"])
        and p.SITE == ref["selection"]["site"],
        "selection",
    )
    hashes["pivot-cube.json"] = p.PRIOR
    jobs = []
    for j in range(3):
        key = f"pivot-401/cube-{j}.json"
        prev = r.screen.raw.read(root / key, hashes)
        job = r.screen.raw.read(root / f"pivot-402/twin-{j}.json", hashes)
        check(
            hashes[key] == ref["hashes"][key]
            and job["job"] == j
            and job["spec"] == p.spec()
            and job["prior"] == p.PRIOR
            and len(job["rows"]) == 16
            and r.digest(job["tokens"])
            and job["tokens"] != prev["tokens"]
            and job["selected"] == p.SITE
            and all(
                job[k] == prev[k]
                for k in (
                    "source",
                    "weights",
                    "parameter",
                    "undo_layers",
                    "permutation_layers",
                    "positions",
                )
            ),
            "matching trunk",
        )
        check(
            len(job["fold"]) == 38
            and all(
                calls == 32 and 0 <= fallback <= 32 and count + 64 * fallback >= 158
                for calls, count, fallback in job["fold"]
            ),
            "preterminal audits",
        )
        for i, row in enumerate(job["rows"]):
            peer = job["rows"][p.prev.prev.partner(i)]
            validate(row, peer)
            old.validate(rerun(row), rerun(peer), (i // 2) % 2)
        jobs.append(job)
    check(len({x["tokens"] for x in jobs}) == 3, "distinct inputs")
    return [j["rows"] for j in jobs], hashes, [j["fold"] for j in jobs]


def cell(jobs, panel, verb, cue, replicas):
    words = p.pairs()[96 * panel : 96 * (panel + 1)]
    info, scores = old.cell(replicas, panel, verb, cue, words=words)
    all_scores = {}
    for host, form in enumerate(old.FORMS):
        rows = [job[8 * panel + p.FRAMES.index((verb, form, cue))] for job in jobs]
        selected = {
            k: m.b.measurements(
                [row["scores"][k] for row in rows],
                words,
                cue == "first",
                p.PANELS[panel],
            )
            for k in sorted(EXTRA)
        }
        for key, bit in (("native", 0), ("whole", p.BIT)):
            for mode in p.prev.MODES:
                selected[key + "." + mode] = scores[
                    p.prev.score_key(63 * host ^ bit, mode)
                ]
        geo = np.vstack([old.geometry(row["control"]) for row in rows])
        parts = np.vstack([np.array(row["split"]) for row in rows])
        components = {
            "zero": int((parts[:, :2] == 0).any(1).sum()),
            "mean": parts.mean(0).tolist(),
            "dose": old.matched(geo),
        }
        info[form] = {
            "geometry": components,
            "extra": old.prev.prev.describe(selected, p.PANELS[panel]),
        }
        all_scores[form] = selected
    return info, scores, all_scores


def change(scores, metric, sign):
    def value(k):
        name = "diff" if metric == "loss" else "lead"
        a = scores[k + ".clean"][name][:, 0]
        b = scores[k + ".swap"][name][:, 0]
        return a if metric == "clean" else a - b

    return {k: sign * (value("native") - value(k)) for k in ("whole", *p.EDITS)}


def compare(x):
    values = {k: x[k] for k in ("whole", "center", "difference", "length", "direction")}
    for k in ("positive", "negative"):
        values[k] = x["whole"] - x[k]
    values["split"] = x["difference"] - x["center"]
    values["shape"] = x["length"] - x["direction"]
    terms = {k + "." + tag: s * v for k, v in values.items() for tag, s in old.SIGNS}
    for parent, parts in (
        ("whole", ("center", "difference")),
        ("difference", ("length", "direction")),
    ):
        for part in parts:
            for tag, s in old.SIGNS:
                terms["equal." + part + "." + tag] = 0.05 + s * (x[parent] - x[part])
    check(len(terms) == 26, "comparison count")
    return terms


def adjudicate(tests, replication, valid):
    out = {}
    for metric in old.METRICS:

        def passed(names, metric=metric):
            return all(
                tests[f"{word}.{metric}.{k}"]["pass"]
                for word in old.FORMS
                for k in names
            )

        complete = valid and passed(["whole.pos", "positive.pos", "negative.pos"])
        info = {"whole": complete}
        for label, k, sign in (
            ("center", "split", "neg"),
            ("difference", "split", "pos"),
            ("length", "shape", "pos"),
            ("direction", "shape", "neg"),
        ):
            info[label] = complete and passed(
                [
                    label + ".pos",
                    k + "." + sign,
                    "equal." + label + ".pos",
                    "equal." + label + ".neg",
                ]
            )
        out[metric] = info
    out["confirmed"] = (
        replication["consistent"] and out["loss"]["whole"] and out["cue"]["whole"]
    )
    return out


def analyze(first, last):
    result = old.analyze(first[:2], last[:2])
    valid = result["eligible"]
    paired = {}
    strict = {}
    for idx, word in enumerate(old.FORMS):
        sign = 1 - 2 * idx
        for cell in (first, last):
            valid = valid and cell[0][word]["geometry"]["dose"]["pass"]
        for metric in old.METRICS:
            if metric == "cue":
                a, b = (change(item[2][word], "loss", sign) for item in (first, last))
                y = {k: b[k] - a[k] for k in b}
            else:
                y = change(last[2][word], metric, sign)
            for key, x in compare(y).items():
                paired[f"{word}.{metric}.{key}.margin"] = (x, 0)
        for key in ("center", "difference", "length", "direction"):
            for mode in p.prev.MODES:
                a, b = (
                    last[2][word][k + "." + mode]["lead"][:, 0] > 0
                    for k in ("native", key)
                )
                for tag, s in old.SIGNS:
                    stat = m.duet.sign(a, b) if sign == s else m.duet.sign(b, a)
                    stat["pass"] = stat["p"] < 0.025 / p.FAMILY
                    strict[word + "." + mode + "." + key + "." + tag] = stat
    check(len(paired) == 208 and len(strict) == 32, "split tests")
    tests = {
        k.removesuffix(".margin"): v
        for k, v in trio_stats.evaluate(paired, family=p.FAMILY).items()
    }
    result["additional"] = {
        "tests": tests,
        "strict": strict,
        "eligible_and_dose": valid,
        "verdict": adjudicate(tests, result["verdict"][p.SITE], valid),
    }
    return result


def main(root=p.ROOT):
    jobs, hashes, fold = load(root)
    replicas = [[rerun(row) for row in job] for job in jobs]
    cells = {}
    for i, panel in enumerate(p.PANELS):
        for verb in ("copy", "report"):
            cells[panel + "." + verb] = analyze(
                *(cell(jobs, i, verb, cue, replicas) for cue in ("first", "last"))
            )
    count = sum(
        len(d[k])
        for item in cells.values()
        for d in (item, item["additional"])
        for k in ("tests", "strict")
    )
    check(count == 2312 <= p.FAMILY, "family")
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "site": p.SITE,
        "fold": fold,
        "count": count,
        "cells": cells,
        "confirmed": all(
            row["additional"]["verdict"]["confirmed"] for row in cells.values()
        ),
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
