"""Audit the two swapped gain rows and score both displacement and intact readout."""

import json

import numpy as np

from experiments.cale import pivot_mixer_report as m
from experiments.cale import pivot_valve as p
from experiments.cale import preflight, trio_stats
from experiments.cale.causal_stats import check

r = m.r
SCORES = (
    "base",
    *(k + "." + tag for k in p.EDITS for tag in ("0", "1", "21", "24", "41", "44")),
)


def parameters(dose):
    check(set(dose) == set(p.EDITS) - {"native"}, "dose count")
    for k, v in dose.items():
        ratio, cosine = r.numbers(v, (2,))
        check(
            abs(ratio - (0.5 if k == "equal" else 1.0)) <= 0.01
            and abs(cosine - (1 if k in ("swap", "equal") else 0)) <= 0.01,
            "dose",
        )


def gains(values):
    check(set(values) == set(p.EDITS), "edits")
    v = {k: r.numbers(a, (64, 4)) for k, a in values.items()}
    check(
        all(
            (0 <= x).all()
            and (x <= 2).all()
            and np.array_equal(x[:, ::2], v["native"][:, ::2])
            for x in v.values()
        ),
        "off-target gains",
    )
    check(
        np.array_equal(v["swap"], v["native"][:, [0, 3, 2, 1]])
        and np.array_equal(v["equal"][:, 1], v["equal"][:, 3]),
        "gain exchange",
    )


def validate(row):
    gains(row["gains"])
    check(set(row["arms"]) == set(m.ARMS), "clamps")
    for arm in row["arms"].values():
        scores = arm["scores"]
        check(
            set(scores) == set(SCORES) and scores["base"] == scores["native.0"],
            "native baseline",
        )
        for rec in scores.values():
            r.screen.validate(rec)
        stats = arm["stats"]
        check(set(stats) == set(p.EDITS), "measures")
        for k, v in stats.items():
            check(
                set(v) == {"pre", "after"}
                and v["pre"] == row["arms"]["0.insert"]["stats"][k]["pre"],
                "common write",
            )
            for observed in v.values():
                x = r.numbers(observed, (64, 3))
                check(
                    x[:, :2].min() >= 0 and abs(x[:, 2]).max() <= 1 + 1.0e-9,
                    "norms and cosine",
                )
        a, b, z = (np.array(stats[k]["pre"]) for k in ("native", "swap", "equal"))
        check(
            np.array_equal(a[:, [1, 0, 2]], b)
            and np.array_equal(z[:, 0], z[:, 1])
            and np.allclose(z[:, 2], (z[:, 0] > 0).astype(float), rtol=0, atol=1.0e-9),
            "equal or exchanged write",
        )


def load(root):
    hashes = {}
    ref = r.screen.raw.read(root / "pivot-polar.json", hashes)
    check(
        hashes.pop(root.name + "/pivot-polar.json") == p.PRIOR
        and preflight.read(root / "pivot-valve-inputs.json") == p.spec(),
        "reference",
    )
    hashes["pivot-polar.json"] = p.PRIOR
    jobs = []
    for j in range(3):
        key = f"pivot-397/polar-{j}.json"
        prev = r.screen.raw.read(root / key, hashes)
        job = r.screen.raw.read(root / f"pivot-398/valve-{j}.json", hashes)
        check(
            hashes[key] == ref["hashes"][key]
            and job["job"] == j
            and job["spec"] == p.spec()
            and job["prior"] == p.PRIOR
            and len(job["rows"]) == 8
            and r.digest(job["tokens"])
            and job["tokens"] != prev["tokens"]
            and job["parameter"] == p.WEIGHT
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
            "matching trunk",
        )
        if jobs:
            check(job["dose"] == jobs[0]["dose"], "same dose")
        parameters(job["dose"])
        for row in job["rows"]:
            validate(row)
        jobs.append(job)
    check(len({job["tokens"] for job in jobs}) == 3, "distinct inputs")
    return [job["rows"] for job in jobs], hashes, jobs[0]["dose"]


def cell(jobs, panel, frame):
    rows = [job[4 * panel + p.FRAMES.index(frame)] for job in jobs]
    words = p.pairs()[96 * panel : 96 * (panel + 1)]
    letters = p.PANELS[panel]
    positions = np.array([int(x[-1] != "J") for x, _ in words])

    def select(values):
        x = (
            np.array(values)
            .reshape(3, 32, 2, -1)
            .transpose(1, 0, 2, 3)
            .reshape(96, 2, -1)
        )
        return x[np.arange(96), positions]

    gain = {k: select([row["gains"][k] for row in rows])[:, [1, 3]] for k in p.EDITS}
    raw = {}
    arms = {}
    for name in m.ARMS:
        items = [row["arms"][name] for row in rows]
        data = {
            k: m.b.measurements(
                [row["scores"][k] for row in items],
                words,
                frame.endswith("first"),
                letters,
            )
            for k in SCORES
        }
        signals = {
            phase: {
                k: select([row["stats"][k][phase] for row in items]) for k in p.EDITS
            }
            for phase in ("pre", "after")
        }
        raw[name] = {"gain": gain, **signals, "scores": data}
        scores = {}
        for k, values in data.items():
            scores[k] = {}
            for j, letter in enumerate(letters):
                lead = values["lead"][:, j]
                scores[k][letter] = {
                    "lead": float(lead.mean()),
                    "diff": float(values["diff"][:, j].mean()),
                    "wins": int((lead > 0).sum()),
                    "ties": int((lead == 0).sum()),
                }
        means = {
            phase: {k: s.mean(0).tolist() for k, s in values.items()}
            for phase, values in signals.items()
        }
        arms[name] = {"scores": scores, **means}
    native = raw["0.insert"]["scores"]["base"]["lead"].reshape(4, 24, 2)
    wins = (native > 0).sum(1)
    means = native.mean(1)
    return {
        "eligible": bool(
            wins.sum(0).min() >= 80 and wins.min() >= 17 and means.min() > 0
        ),
        "wins": wins.tolist(),
        "means": means.tolist(),
        "arms": arms,
        "gain": {k: v.mean(0).tolist() for k, v in gain.items()},
    }, raw


def contrasts(last, first, name):
    sign = 1 if name.endswith("insert") else -1
    terms = {}

    def add(k, v):
        check(k not in terms, "unique")
        terms[k] = (v, 0)

    for phase in ("pre", "gain", "after") if name == "0.insert" else ("after",):
        gap = {k: row[:, 0] - row[:, 1] for k, row in last[phase].items()}
        add(phase + ".native", gap["native"])
        add(phase + ".swap", -gap["swap"])
        for control in ("plus", "minus"):
            add(phase + "." + control, gap[control] - gap["swap"])
    for metric in ("lead", "diff"):

        def effects(record, field=metric):
            scores = record["scores"]

            def score(k):
                return scores[k][field][:, 0]

            direct = {k: sign * (score(k + ".0") - score(k + ".1")) for k in p.EDITS}
            transfer = {
                j: {
                    k: {
                        i: sign * (score("base") - score(f"{k}.{i}{j}"))
                        for i in p.SOURCES
                    }
                    for k in p.EDITS
                }
                for j in p.READERS
            }
            return direct, transfer

        orig, data = effects(last)
        counter, other = effects(first)
        for control in ("native", "plus", "minus"):
            v = orig["swap"] - orig[control]
            add("direct." + metric + "." + control, v)
            if metric == "diff":
                add("direct.cue." + control, v - (counter["swap"] - counter[control]))
        for j in p.READERS:
            a = data[j]
            b = other[j]
            tag = f"{j}.{metric}"
            for k in ("native", "swap"):
                for i in p.SOURCES:
                    add(f"transfer.{tag}.{k}.{i}", a[k][i])
            gap = {k: x[2] - x[4] for k, x in a.items()}
            opposite = {k: x[2] - x[4] for k, x in b.items()}
            add("reverse." + tag + ".native", gap["native"])
            add("reverse." + tag + ".swap", -gap["swap"])
            for control in ("plus", "minus"):
                v = gap[control] - gap["swap"]
                add("control." + tag + "." + control, v)
                if metric == "diff":
                    add(
                        f"cue.{j}." + control,
                        v - (opposite[control] - opposite["swap"]),
                    )
            add("equal." + tag + ".lower", p.prev.BAND + gap["equal"])
            add("equal." + tag + ".upper", p.prev.BAND - gap["equal"])
    check(len(terms) == 57 + 8 * (name == "0.insert"), "contrast inventory")
    return {name + "." + k + ".margin": v for k, v in terms.items()}


def analyze(last, first):
    terms = {}
    strict = {}
    for name in m.ARMS:
        data = last[1][name]
        terms.update(contrasts(data, first[1][name], name))
        for k in ("native", "swap"):
            x, y = (data["scores"][k + s]["lead"][:, 0] > 0 for s in (".0", ".1"))
            result = m.duet.sign(x, y) if name.endswith("insert") else m.duet.sign(y, x)
            result["pass"] = result["p"] < 0.025 / p.FAMILY
            strict[name + "." + k] = result
    results = trio_stats.evaluate(terms, family=p.FAMILY)
    eligible = first[0]["eligible"] and last[0]["eligible"]
    tests = {}
    for name in m.ARMS:
        verdict = {"eligible": eligible}
        for tag, n in (
            ("gain", 4),
            ("pre", 4),
            ("after", 4),
            ("transfer", 16),
            ("reverse", 8),
            ("control", 8),
            ("cue", 4),
            ("equal", 8),
            ("direct", 9),
        ):
            prefix = "0.insert" if tag in ("gain", "pre") else name
            values = [
                v["pass"]
                for key, v in results.items()
                if key.startswith(prefix + "." + tag + ".")
            ]
            check(len(values) == n, "coverage")
            verdict[tag] = eligible and all(values)
        verdict["strict"] = eligible and all(
            strict[name + "." + k]["pass"] for k in ("native", "swap")
        )
        verdict["path"] = all(
            verdict[k]
            for k in ("gain", "pre", "after", "transfer", "reverse", "control", "cue")
        )
        tests[name] = verdict
    return {
        "comparisons": results,
        "strict": strict,
        "tests": tests,
        "verdict": m.aggregate(list(tests.values())),
    }


def main(root=p.ROOT):
    jobs, hashes, dose = load(root)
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
    check(total == 976 <= p.FAMILY, "budget")
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "dose": dose,
        "tests": total,
        "cells": cells,
        "verdict": m.aggregate(verdicts),
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
