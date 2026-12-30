"""Check independent wording replication and interventions before and after multiplication."""

import json

import numpy as np

from experiments.cale import pivot_bilinear as p
from experiments.cale import pivot_corners_report as c
from experiments.cale import preflight, trio_stats
from experiments.cale.causal_stats import check

r = c.r
ref = c.ref


def changed_values(x):
    a, b, h, v = x.T
    cross = (h - a) * (v - b)
    return {
        "linear": c.bf16(h * v - cross),
        "double": c.bf16(h * v + cross),
        "peer": c.bf16(a * b)[np.arange(len(x)) ^ 1],
    }


def validate(row):
    ref.validate(row)
    c.validate(row["trace"], row)
    check(set(row["extra"]) == set(p.EDITS), "intervention coverage")
    x = r.numbers(row["trace"]["h5"]["factors"], (64, 4))
    states = c.corners(x)
    refs = {"original": row["arms"]["clean"]["scores"]}
    for part in p.prev.FACTORS:
        refs[part] = row["arms"]["h5"]["local"]["insert." + part]
    for label, target in changed_values(x).items():
        rec = row["extra"][label]
        check(np.array_equal(r.numbers(rec["value"], (64,)), target), "new product")
        e, inner = r.numbers(rec["reflection"], (64, 2)).T
        a, b = r.numbers(rec["energy"], (64, 2), True).T
        check(
            np.allclose(a, e, atol=0, rtol=2 * np.finfo(np.float32).eps)
            and (e >= abs(inner)).all()
            and not b[a == 0].any()
            and not a[target == states["original"]].any(),
            "intervention energy",
        )
        for code in ("scores", "mirror"):
            r.screen.validate(rec[code])
            for field, v in rec[code].items():
                check(
                    np.array_equal(
                        np.array(v)[a == 0], np.array(refs["original"][field])[a == 0]
                    ),
                    "unchanged projection",
                )
        for key, z in states.items():
            same = target == z
            for k, v in rec["scores"].items():
                check(
                    np.array_equal(np.array(v)[same], np.array(refs[key][k])[same]),
                    "same scalar",
                )


def load(root):
    check(
        preflight.read(root / "pivot-bilinear-inputs.json") == p.spec(),
        "confirmation plan",
    )
    hashes = {}
    report = r.screen.raw.read(root / "pivot-corners.json", hashes)
    hashes["pivot-corners.json"] = hashes.pop(root.name + "/pivot-corners.json")
    check(report == c.main(root) and report["pilot"]["eligible"], "validated wording")
    hashes.update(report["hashes"])
    jobs = []
    for j in range(3):
        job = r.screen.raw.read(root / f"pivot-391/bilinear-{j}.json", hashes)
        old = preflight.read(root / f"pivot-390/corners-{j}.json")
        check(
            job["spec"] == p.spec()
            and job["prior"] == hashes["pivot-corners.json"]
            and job["job"] == j
            and job["source"] == old["source"]
            and job["weights"] == old["weights"]
            and job["permutation_layers"] == 40
            and job["undo_layers"] == 2
            and len(job["rows"]) == 8
            and r.digest(job["tokens"]),
            "worker",
        )
        for row in job["rows"]:
            validate(row)
        jobs.append(job["rows"])
    return jobs, hashes


def extra(jobs, words, i, frame, regular, meta):
    panel = p.PANELS[i]
    idx = i * 4 + p.prev.LABELS.index(frame)
    targets = np.array(
        [
            [ord(a[0]) - 65] * 2 if frame.endswith("first") else [9, ord(panel[1]) - 65]
            for a, _ in words
        ]
    )
    flip = np.array([a[-1] != "J" for a, b in words])
    summary = {letter: {} for letter in panel}
    effects = {}
    factors = meta["h5"]["factors"]
    product = c.bf16(factors[..., 0] * factors[..., 1])
    for edit in p.EDITS:

        def read(path, key=edit):
            objs = [job[idx]["extra"][key] for job in jobs]
            for name in path.split("."):
                objs = [obj[name] for obj in objs]
            a = (
                np.asarray(objs)
                .reshape(3, 32, 2, -1)
                .transpose(1, 0, 2, 3)
                .reshape(96, 2, -1)
            )
            a[flip] = a[flip, ::-1]
            return a

        delta = read("value")[..., 0] - product
        dot = delta * (product[:, ::-1] - product)
        moves = {"numerator": dot[:, 0]}
        reflection = read("reflection")
        for j, letter in enumerate(panel):
            e, d = reflection[:, j].sum(0)
            summary[letter][edit] = {
                "cosine": float(d / e) if e > 0 else None,
                "valid": bool(e > 0 and abs(d / e) <= 0.2),
                "ratio": c.ratio(dot[:, j], (product[:, 1 - j] - product[:, j]) ** 2),
                "stationary": int((reflection[:, j, 0] == 0).sum()),
            }
        for name in ("scores", "mirror"):
            scores = read(name + ".letters")
            vals, top = read(name + ".values"), read(name + ".top")
            lead = np.take_along_axis(scores, targets[..., None], axis=-1)[
                ..., 0
            ] - np.where(top[..., 0] == targets + 32, vals[..., 1], vals[..., 0])
            diff = scores[..., 9] - scores[..., ord(panel[1]) - 65]
            for k, v in (("lead", lead), ("diff", diff)):
                shift = v - regular[1][k]["clean"]
                moves[name + "." + k] = shift[:, 0]
                for j, letter in enumerate(panel):
                    summary[letter][edit][name + "." + k] = float(shift[:, j].mean())
                    summary[letter][edit][name + ".wins"] = int((lead[:, j] > 0).sum())
        effects[edit] = moves
    return summary, effects


def cell(jobs, i, frame):
    words = p.prev.reserve()[96 * i : 96 * (i + 1)]
    regular = ref.cell(jobs, i, frame, pairs=p.prev.reserve(), frames=p.prev.LABELS)
    meta = c.collect(jobs, words, 4 * i + p.prev.LABELS.index(frame))
    factors, terms = c.detail(meta, regular, p.PANELS[i])
    changes, edits = extra(jobs, words, i, frame, regular, meta)
    return dict(regular[0], factors=factors, edits=changes), regular, terms, edits


def test_effects(current, first):
    record, regular, terms, edits = current
    origin = ref.analyze(regular, first[1])
    contrasts = {}

    def add(label, a):
        key = label + ".margin"
        check(key not in contrasts, "unique contrast")
        contrasts[key] = (a, 0)

    t = terms["h5"]
    add("identity.gate", t["gate"])
    add("identity.up", -t["up"])
    add("identity.linear", -t["gate"] - t["up"])
    add("identity.full", -t["total"])
    add("identity.exact", -t["unrounded"])
    add("identity.rounding", -t["total"] - 10 * abs(t["rounding"]))
    add("identity.linear_bf16", -edits["linear"]["numerator"])
    for mode in ref.MODES:
        for factor in p.prev.FACTORS:
            direction = (1 if mode == "insert" else -1) * (
                1 if factor == "gate" else -1
            )
            for stage in ("product", "column", "residual"):
                k = f"{mode}.{factor}.{stage}"
                add("transfer." + k, direction * t[k])
                for side in ("positive", "negative"):
                    add(
                        "transfer." + k + "." + side,
                        direction * (t[k] - terms["h5." + side][k]),
                    )
    for name, sign in (("linear", 1), ("peer", -1)):
        last = edits[name]
        earlier = first[3][name]
        for field in ("lead", "diff"):
            a = sign * last["scores." + field]
            add(name + "." + field, a)
            add(name + "." + field + ".control", a - sign * last["mirror." + field])
        cue = sign * (last["scores.diff"] - earlier["scores.diff"])
        add(name + ".cue", cue)
        add(
            name + ".cue.control",
            cue - sign * (last["mirror.diff"] - earlier["mirror.diff"]),
        )
    results = trio_stats.evaluate(contrasts, family=p.FAMILY)

    def passed(prefix):
        values = [v["pass"] for k, v in results.items() if k.startswith(prefix + ".")]
        return bool(values) and all(values)

    path = origin["decisions"]["h5"]
    both = record["eligible"] and first[0]["eligible"]
    out = {
        "clean": both,
        "identity": both and passed("identity"),
        "transfer": both
        and origin["quality"]["h5"]["origin"]
        and passed("transfer")
        and all(
            stage["undefined_axis"] == 0
            for name in p.prev.SOURCES[:3]
            for stage in record["factors"]["J"][name]["stages"].values()
        ),
        "scores": all(
            path[k]
            for k in (
                "gate_path_cue",
                "up_path_cue",
                "complement_gate",
                "complement_up",
                "both_cue",
            )
        ),
        "strict": all(path["strict_" + k] for k in ("total", "insert", "repair")),
    }
    for edit in ("linear", "peer"):
        out[edit] = (
            both
            and passed(edit)
            and all(cell["edits"]["J"][edit]["valid"] for cell in (record, first[0]))
        )
    out["mechanism"] = all(v for k, v in out.items() if k != "strict")
    return {"repeat": origin, "contrasts": results, "verdict": out}


def main(root=p.ROOT):
    jobs, hashes = load(root)
    cells = {}
    budget = 0
    decisions = []
    for i, panel in enumerate(p.PANELS):
        for cue in ("copy", "report"):
            first = cell(jobs, i, cue + "_first")
            last = cell(jobs, i, cue + "_last")
            test = test_effects(last, first)
            budget += len(test["repeat"]["contrasts"]) + 18 + len(test["contrasts"])
            cells[panel + "." + cue + "_first"] = first[0]
            cells[panel + "." + cue + "_last"] = dict(last[0], **test)
            decisions.append(test["verdict"])
    check(len(decisions) == 4 and budget <= p.FAMILY, "family")
    verdict = {k: all(v[k] for v in decisions) for k in decisions[0]}
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "tests": budget,
        "verdict": verdict,
        "cells": cells,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
