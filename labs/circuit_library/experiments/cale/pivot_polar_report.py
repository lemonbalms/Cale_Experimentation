"""Judge length, direction and reader effects on independently held prompts."""

import json

import numpy as np

from experiments.cale import pivot_mixer_report as m
from experiments.cale import pivot_polar as p
from experiments.cale import preflight, trio_stats
from experiments.cale.causal_stats import check

r = m.r
TRANSFERS = tuple(
    f"{s}.{a}{b}" for s in p.READERS for a in p.SOURCES for b in p.SOURCES
)
CROSS = tuple(k for k in TRANSFERS if k[-1] != k[-2])
ROTATED = ("4.24", "4.42")
SCORES = (
    "base",
    "joint",
    *TRANSFERS,
    *(k + t for k in ROTATED for t in ("+", "-")),
    *(
        f"{slot}.{mask}.{source}"
        for slot in p.READERS
        for mask in range(8)
        if mask != (7 if slot == 4 else 0)
        for source in (0, *p.SOURCES)
    ),
)


def matched(stats):
    marks = {}
    expected = set(CROSS) | {"before", "after"}
    check(set(stats) == expected, "move labels")
    for k in expected:
        table = np.asarray(stats[k])
        check(
            table.ndim == 2
            and table.shape[1] == 3
            and np.isfinite(table).all()
            and table[:, :2].min() >= 0
            and abs(table[:, 2]).max() <= 1 + 1e-9,
            "length geometry",
        )
    n = stats["after"]
    check(len({len(v) for v in stats.values()}) == 1, "aligned lengths")
    for k in CROSS:
        a, b = map(int, k[-2:])
        x = stats[k]
        direction = n[:, p.SOURCES.index(a)]
        target = n[:, p.SOURCES.index(b)]
        check(np.array_equal(direction, x[:, 1]), "requested direction")
        q = (direction > 0) & (target > 0)
        check(not x[~q, 0].any(), "unidentified direction")
        length = np.abs(
            np.divide(x[:, 0], target, out=np.ones_like(target), where=q) - 1
        )
        angle = np.where(q, abs(1 - x[:, 2]), 0.0)
        marks[k] = {
            "max_error": float(length.max()),
            "max_angle": float(angle.max()),
            "undefined": int((~q).sum()),
            "valid": bool(q.all() and max(length.max(), angle.max()) <= 1e-5),
        }
    return marks


def validate(row):
    check(set(row) == set(m.ARMS), "clamps")
    prior = None
    for arm in row.values():
        scores = arm["scores"]
        check(
            set(scores) == set(SCORES) and set(arm["geometry"]) == set(ROTATED),
            "all arms",
        )
        stats = {k: r.numbers(v, (64, 3)) for k, v in arm["stats"].items()}
        matched(stats)
        if prior is not None:
            check(np.array_equal(prior, stats["before"]), "common write")
        prior = stats["before"]
        for rec in scores.values():
            r.screen.validate(rec)
        for k, values in arm["geometry"].items():
            table = r.numbers(values, (64, 6))
            m.perp.geometry(table)
            z = table[:, 0] == 0
            for suffix in ("", "+", "-"):
                for key, v in scores[k + suffix].items():
                    check(
                        np.array_equal(
                            np.array(v)[z], np.array(scores["base"][key])[z]
                        ),
                        "stationary",
                    )


def load(root):
    hashes = {}
    ref = r.screen.raw.read(root / "pivot-crossbar.json", hashes)
    check(
        hashes.pop(root.name + "/pivot-crossbar.json") == p.PRIOR
        and ref["verdict"]["path"]
        and ref["verdict"]["weight"]
        and preflight.read(root / "pivot-polar-inputs.json") == p.spec(),
        "selection",
    )
    hashes["pivot-crossbar.json"] = p.PRIOR
    jobs = []
    for j in range(3):
        key = f"pivot-396/crossbar-{j}.json"
        prev = r.screen.raw.read(root / key, hashes)
        job = r.screen.raw.read(root / f"pivot-397/polar-{j}.json", hashes)
        check(
            hashes[key] == ref["hashes"][key]
            and job["job"] == j
            and job["spec"] == p.spec()
            and job["prior"] == p.PRIOR
            and len(job["rows"]) == 8
            and r.digest(job["tokens"])
            and job["tokens"] != prev["tokens"]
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
            "matched trunk",
        )
        for row in job["rows"]:
            validate(row)
        jobs.append(job)
    check(len({job["tokens"] for job in jobs}) == 3, "job tokens")
    return [job["rows"] for job in jobs], hashes


def cell(jobs, panel, frame):
    index = 4 * panel + p.FRAMES.index(frame)
    words = p.pairs()[96 * panel : 96 * (panel + 1)]
    letters = p.PANELS[panel]
    data = {}
    arms = {}
    for name in m.ARMS:
        rows = [job[index][name] for job in jobs]
        geom = {
            k: m.perp.geometry(np.concatenate([row["geometry"][k] for row in rows]))
            for k in ROTATED
        }
        data[name] = {
            k: m.b.measurements(
                [row["scores"][k] for row in rows],
                words,
                frame.endswith("first"),
                letters,
            )
            for k in SCORES
        }
        stats = {
            k: np.concatenate([row["stats"][k] for row in rows])
            for k in rows[0]["stats"]
        }
        marks = matched(stats)
        observed = {}
        for k in ("before", "after"):
            pairs = (
                stats[k].reshape(3, 32, 2, 3).transpose(1, 0, 2, 3).reshape(96, 2, 3)
            )
            v = pairs[np.arange(96), np.array([int(x[-1] != "J") for x, _ in words])]
            observed[k] = {
                "length2": float(v[:, 0].mean()),
                "length4": float(v[:, 1].mean()),
                "larger": int((v[:, 0] > v[:, 1]).sum()),
                "cosine": float(v[:, 2].mean()),
                "min_cosine": float(v[:, 2].min()),
            }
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
            "matched": marks,
            "signals": observed,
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


def baseline(slot, mask, source):
    if mask == (7 if slot == 4 else 0):
        return f"{slot}.{source}{source}" if source else "base"
    return f"{slot}.{mask}.{source}"


def contrasts(last, first, name):
    terms = {}
    sign = 1 if name.endswith("insert") else -1

    def add(key, v):
        check(key not in terms, "unique margin")
        terms[key] = (v, 0)

    for metric in ("lead", "diff"):

        def effect(key, base="base", data=last, field=metric):
            return sign * (data[base][field][:, 0] - data[key][field][:, 0])

        for slot in p.READERS:
            a, b, c, d = [effect(f"{slot}.{tag}") for tag in ("22", "24", "42", "44")]
            # (22-44) and (42-24) equal length +/- direction averaged across the other factor.
            add(f"natural.{slot}.{metric}", a - d)
            add(f"length.{slot}.{metric}.2", a - b)
            add(f"length.{slot}.{metric}.4", c - d)
            add(f"larger_length.{slot}.{metric}", c - b)
            add(f"larger_direction.{slot}.{metric}", b - c)
            for size, change in ((2, a - c), (4, b - d)):
                add(f"direction2.{slot}.{metric}.{size}", change)
                add(f"direction4.{slot}.{metric}.{size}", -change)
                add(f"equivalent.{slot}.{metric}.{size}.upper", p.BAND - change)
                add(f"equivalent.{slot}.{metric}.{size}.lower", p.BAND + change)
            for src in p.SOURCES:
                cube = [
                    effect(baseline(slot, j, src), baseline(slot, j, 0))
                    for j in range(8)
                ]

                def compare(tag, v, host=slot, key=src, field=metric):
                    for label, q in (("up", v), ("down", -v)):
                        add(f"reader.{tag}.{label}.{host}.{key}.{field}", q)

                compare("all", cube[7] - cube[0])
                for j, part in enumerate(p.PARTS):
                    compare(part + "_first", cube[1 << j] - cube[0])
                    compare(part + "_last", cube[7] - cube[7 ^ (1 << j)])
        for k in ROTATED:
            for suffix, label in (("", "raw"), ("+", "positive"), ("-", "negative")):
                ref = k + suffix if suffix else "base"
                value = effect(k, ref)
                add(f"control.{k}.{metric}.{label}", value)
                if metric == "diff":
                    add(f"control.{k}.cue.{label}", value - effect(k, ref, first))
    check(len(terms) == 182, "contrast count")
    return {name + "." + k + ".margin": v for k, v in terms.items()}


def analyze(last, first):
    terms = {}
    strict = {}
    for name in m.ARMS:
        data = last[1][name]
        terms.update(contrasts(data, first[1][name], name))
        for k in ROTATED:
            x, y = (data[u]["lead"][:, 0] > 0 for u in ("base", k))
            result = m.duet.sign(x, y) if name.endswith("insert") else m.duet.sign(y, x)
            result["pass"] = result["p"] < 0.025 / p.FAMILY
            strict[name + "." + k] = result
    results = trio_stats.evaluate(terms, family=p.FAMILY)
    eligible = first[0]["eligible"] and last[0]["eligible"]
    tests = {}
    for name in m.ARMS:
        slots = [z[0]["arms"][name] for z in (first, last)]
        match = all(x["valid"] for arm in slots for x in arm["matched"].values())
        geometry = all(x["valid"] for arm in slots for x in arm["geometry"].values())

        def passed(tag, n, prefix=name + "."):
            subset = [
                v["pass"]
                for k, v in results.items()
                if k.startswith(prefix + tag + ".")
            ]
            check(len(subset) == n, "test coverage")
            return eligible and all(subset)

        verdict = {"eligible": eligible, "matched": match, "geometry": geometry}
        for k, n in (
            ("natural", 4),
            ("length", 8),
            ("larger_length", 4),
            ("larger_direction", 4),
            ("direction2", 8),
            ("direction4", 8),
            ("equivalent", 16),
            ("control", 18),
        ):
            verdict[k] = passed(k, n) and (k == "natural" or match)
        verdict["control"] &= geometry
        verdict["dominant"] = all(
            verdict[tag] for tag in ("natural", "length", "larger_length", "control")
        )
        verdict["strict"] = (
            eligible and match and all(strict[name + "." + k]["pass"] for k in ROTATED)
        )
        for label in ("up", "down"):
            verdict["all_" + label] = passed(f"reader.all.{label}", 8)
            for part in p.PARTS:
                verdict[part + "_" + label] = all(
                    passed(f"reader.{part}_{side}.{label}", 8)
                    for side in ("first", "last")
                )
        tests[name] = verdict
    return {
        "comparisons": results,
        "strict": strict,
        "tests": tests,
        "verdict": m.aggregate(list(tests.values())),
    }


def main(root=p.ROOT):
    jobs, hashes = load(root)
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
    check(total == 2944 <= p.FAMILY, "budget")
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "tests": total,
        "cells": cells,
        "verdict": m.aggregate(verdicts),
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
