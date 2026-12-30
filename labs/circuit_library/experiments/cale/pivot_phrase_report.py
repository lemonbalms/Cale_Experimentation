"""Audit the crossed prompts and separate weight, gain, and readout contrasts."""

import json

import numpy as np

from experiments.cale import pivot_phrase as p
from experiments.cale import pivot_valve_report as v
from experiments.cale import preflight, trio_stats
from experiments.cale.causal_stats import check

r, m = v.r, v.m
SCORES = tuple(k + "." + s for k in p.EDITS for s in ("0", "1", "s2", "s4"))
SIGNS = (("pos", 1), ("neg", -1))


def validate(row):
    gains = row["gains"]
    check(set(gains) == set(p.EDITS) | {"equal"}, "gain set")
    v.gains({k: gains[k] for k in p.prev.EDITS})
    native = np.array(gains["native"])
    for j, idx in (("both2", 1), ("both4", 3)):
        check(np.array_equal(gains[j], native[:, [0, idx, 2, idx]]), "matched gains")
    block = r.numbers(row["block"], (64, 2, 4))
    check(set(row["logits"]) == set(p.prev.EDITS), "logit coverage")
    z = {k: r.numbers(x, (64, 4)) for k, x in row["logits"].items()}
    check(
        np.array_equal(z["swap"], z["native"][:, [0, 3, 2, 1]])
        and np.array_equal(z["equal"][:, 1], z["equal"][:, 3]),
        "logit swap",
    )
    for k, b in z.items():
        estimate = 2 / (1 + np.exp(-b))
        check(
            np.array_equal(b[:, ::2], z["native"][:, ::2])
            and abs(estimate - gains[k]).max() <= 0.004,
            "sigmoid",
        )
    d, t = block.sum(2).T
    n = z["native"]
    # Single-rounding is a diagnostic. The live matmul can round partial sums.
    # Apply the same coarse corruption guard to all three projections.
    err = abs(n[:, 1] - n[:, 3] - d)
    check(err.max() < 0.2, "native axis")
    for k, sign in (("minus", -1), ("plus", 1)):
        # Include rounding of the rotated weights and both output logits.
        check(
            abs(z[k][:, 1] - z[k][:, 3] - (d + sign * 2 * t)).max() < 0.2,
            "rotated axis",
        )
    check(set(row["arms"]) == set(m.ARMS), "arms")
    for arm in row["arms"].values():
        check(set(arm) == set(SCORES), "scores")
        for item in arm.values():
            r.screen.validate(item)
        for a, b, c in (("both2", "native", "swap"), ("both4", "swap", "native")):
            check(
                arm[a + ".s2"] == arm[b + ".s2"] and arm[a + ".s4"] == arm[c + ".s4"],
                "isolated reader",
            )
    return err, err > 0.004 * (abs(n[:, 1]) + abs(n[:, 3])) + 1e-4


def load(root):
    hashes = {}
    ref = r.screen.raw.read(root / "pivot-valve.json", hashes)
    check(
        hashes.pop(root.name + "/pivot-valve.json") == p.PRIOR
        and preflight.read(root / "pivot-phrase-inputs.json") == p.spec(),
        "reference",
    )
    hashes["pivot-valve.json"] = p.PRIOR
    jobs = []
    audit = []
    for j in range(3):
        key = f"pivot-398/valve-{j}.json"
        prev = r.screen.raw.read(root / key, hashes)
        job = r.screen.raw.read(root / f"pivot-399/phrase-{j}.json", hashes)
        check(
            hashes[key] == ref["hashes"][key]
            and job["job"] == j
            and job["spec"] == p.spec()
            and job["prior"] == p.PRIOR
            and len(job["rows"]) == 16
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
                    "dose",
                )
            ),
            "matching trunk",
        )
        verb, reply, cue = job["positions"]
        check(
            0 < verb < cue == 23 < reply < 40
            and (not jobs or job["positions"] == jobs[0]["positions"]),
            "word positions",
        )
        v.parameters(job["dose"])
        for row in job["rows"]:
            audit.append(validate(row))
        jobs.append(job)
    check(len({j["tokens"] for j in jobs}) == 3, "distinct inputs")
    err, miss = [np.concatenate(items) for items in zip(*audit, strict=True)]
    return (
        [j["rows"] for j in jobs],
        hashes,
        jobs[0]["positions"],
        {
            "n": len(err),
            "single_rounding_misses": int(miss.sum()),
            "max": float(err.max()),
            "mean": float(err.mean()),
        },
    )


def select(values, words):
    pos = np.array([int(x[-1] != "J") for x, _ in words])
    a = np.array(values).reshape(3, 32, 2, -1).transpose(1, 0, 2, 3).reshape(96, 2, -1)
    return a[np.arange(96), pos]


def gap(x):
    return x[:, 1] - x[:, 3]


def describe(scores, letters):
    return {
        k: {
            ch: {
                "lead": float(x["lead"][:, i].mean()),
                "diff": float(x["diff"][:, i].mean()),
                "wins": int((x["lead"][:, i] > 0).sum()),
                "ties": int((x["lead"][:, i] == 0).sum()),
            }
            for i, ch in enumerate(letters)
        }
        for k, x in scores.items()
    }


def eligibility(scores):
    lead = scores["lead"].reshape(4, 24, 2)
    wins = (lead > 0).sum(1)
    means = lead.mean(1)
    return {
        "eligible": bool(
            wins.sum(0).min() >= 80 and wins.min() >= 17 and means.min() > 0
        ),
        "wins": wins.tolist(),
        "means": means.tolist(),
    }


def cell(jobs, panel, frame):
    words = p.pairs()[96 * panel : 96 * (panel + 1)]
    rows = [job[8 * panel + p.FRAMES.index(frame)] for job in jobs]
    block = select([x["block"] for x in rows], words).reshape(96, 2, 4)
    d, t = block.sum(2).T
    gain = {k: select([x["gains"][k] for x in rows], words) for k in p.EDITS}
    z = {k: select([x["logits"][k] for x in rows], words) for k in p.prev.EDITS}
    error = gap(z["minus"]) - gap(z["swap"]) - 2 * (d - t)
    axes = {
        "d": d,
        "t": t,
        "contrast": d - t,
        "gain": gap(gain["native"]),
        "weight": gap(gain["minus"]) - gap(gain["swap"]),
    }
    data = {}
    arms = {}
    for arm in m.ARMS:
        scores = {
            k: m.b.measurements(
                [row["arms"][arm][k] for row in rows],
                words,
                frame[-1] == "first",
                p.PANELS[panel],
            )
            for k in SCORES
        }
        data[arm] = scores
        arms[arm] = describe(scores, p.PANELS[panel])
        for metric in ("lead", "diff"):
            q, _ = effects(scores, arm, metric)
            axes[arm + "." + metric + ".native"] = q["native"]
            axes[arm + "." + metric + ".weight"] = q["minus"] - q["swap"]
    summary = {
        **eligibility(data["0.insert"]["native.0"]),
        "block": block.mean(0).tolist(),
        "axes": {k: float(q.mean()) for k, q in axes.items()},
        "gain": {k: y[:, [1, 3]].mean(0).tolist() for k, y in gain.items()},
        "ties": int((axes["gain"] == 0).sum()),
        "rounding": [float(error.mean()), float(abs(error).max())],
        "scores": arms,
    }
    return summary, axes, data, block[:, 0] - block[:, 1], gap(gain["swap"])


def effects(scores, arm, metric):
    sign = 1 if arm.endswith("insert") else -1

    def score(k):
        return scores[k][metric][:, 0]

    return (
        {k: sign * (score(k + ".s4") - score(k + ".s2")) for k in p.EDITS},
        {k: sign * (score(k + ".0") - score(k + ".1")) for k in p.EDITS},
    )


def simple(a, b, c, d):
    return {
        "verb0": c - a,
        "verb1": d - b,
        "reply0": b - a,
        "reply1": d - c,
        "interaction": (d - b) - (c - a),
        "diagonal": d - a,
    }


def factorial(values):
    delta = simple(*values)
    terms = {}
    for tag, sgn in SIGNS:
        for k, x in delta.items():
            terms[f"{k}.{tag}"] = sgn * x
        for u, w in (("verb", "reply"), ("reply", "verb")):
            for i in "01":
                for j in "01":
                    for q, s in SIGNS:
                        terms[f"dominance.{u}{i}.{tag}.{w}{j}.{q}"] = (
                            sgn * delta[u + i] - s * delta[w + j]
                        )
    check(len(terms) == 44, "factorial")
    return terms


def reader(last, first, arm):
    terms = {}
    strict = {}
    for metric in ("lead", "diff"):
        gap, direct = effects(last, arm, metric)
        prev, _ = effects(first, arm, metric)
        terms["reverse." + metric + ".native"] = gap["native"]
        terms["reverse." + metric + ".swap"] = -gap["swap"]
        for label in ("both2", "both4"):
            for tag, s in SIGNS:
                terms[f"equal.{metric}.{label}.{tag}"] = 0.05 + s * gap[label]
        for label in ("plus", "minus"):
            terms["weight." + metric + "." + label] = gap[label] - gap["swap"]
        for tag, s in SIGNS:

            def common(x, s=s):
                return x["native"] - x["swap"] - s * (x["both2"] - x["both4"])

            terms["matched." + metric + "." + tag] = common(gap)
            terms["direct." + metric + "." + tag] = (
                direct["swap"]
                - direct["native"]
                - s * (direct["both2"] - direct["both4"])
            )
            if metric == "diff":
                terms["cue." + tag] = common(gap) - common(prev)
    for k in ("native", "swap"):
        x, y = (last[k + s]["lead"][:, 0] > 0 for s in (".0", ".1"))
        result = m.duet.sign(x, y) if arm.endswith("insert") else m.duet.sign(y, x)
        result["pass"] = result["p"] < 0.025 / p.FAMILY
        strict[k] = result
    check(len(terms) == 26, "reader test count")
    return terms, strict


def analyze(jobs, idx):
    cells = {}
    terms = {}
    strict = {}
    raw = []
    for a, b in p.PHRASES:
        first, last = [cell(jobs, idx, (a, b, c)) for c in ("first", "last")]
        key = a + "." + b
        raw.append(last)
        cells[key] = {"first": first[0], "last": last[0]}
        gains = last[1]
        terms[key + ".gain.native"] = gains["gain"]
        terms[key + ".gain.swap"] = -last[4]
        for arm in m.ARMS:
            tests, signs = reader(last[2][arm], first[2][arm], arm)
            prefix = key + "." + arm + "."
            terms.update({prefix + k: x for k, x in tests.items()})
            strict.update({prefix + k: x for k, x in signs.items()})
    for key in raw[0][1]:
        tests = factorial([x[1][key] for x in raw])
        terms.update({"words." + key + "." + k: x for k, x in tests.items()})
    check(len(terms) == 1348 and len(strict) == 32, "family")
    out = trio_stats.evaluate(
        {k + ".margin": (v, 0) for k, v in terms.items()}, family=p.FAMILY
    )
    tests = {k.removesuffix(".margin"): v for k, v in out.items()}
    eligible = all(
        cell[c]["eligible"] for cell in cells.values() for c in ("first", "last")
    )
    for k, item in cells.items():
        tally = {}
        for tag, n in (
            ("gain", 2),
            ("reverse", 16),
            ("matched", 16),
            ("equal", 32),
            ("cue", 8),
            ("direct", 16),
            ("weight", 16),
        ):
            selected = [
                v
                for name, v in tests.items()
                if name.startswith(k + ".") and "." + tag + "." in name
            ]
            check(len(selected) == n, "condition coverage")
            tally[tag] = sum(v["pass"] for v in selected)
        tally["strict"] = sum(
            v["pass"] for name, v in strict.items() if name.startswith(k + ".")
        )
        item["counts"] = tally
        item["matched_path"] = bool(
            item["first"]["eligible"]
            and item["last"]["eligible"]
            and all(
                tally[k] == n
                for k, n in (
                    ("gain", 2),
                    ("reverse", 16),
                    ("matched", 16),
                    ("equal", 32),
                    ("cue", 8),
                )
            )
        )
    blocks = simple(*(x[3] for x in raw))
    return {
        "cells": cells,
        "eligible": eligible,
        "tests": tests,
        "strict": strict,
        "blocks": {k: x.mean(0).tolist() for k, x in blocks.items()},
    }, list(raw[0][1])


def selection(panels):
    result = {}
    for tok in ("verb", "reply"):
        simple = [(row, tok + i) for row in panels.values() for i in "01"]
        floor = min(
            row["tests"]["words.contrast." + k + ".pos"]["mean"] for row, k in simple
        )
        blocks = np.array([row["blocks"][k] for row, k in simple]).min(0)
        result[tok] = {"minimum": floor, "blocks": blocks.tolist()}
    token = max(result, key=lambda k: result[k]["minimum"])
    return {
        "token": token,
        "block": int(np.argmax(result[token]["blocks"])) + 1,
        "candidates": result,
    }


def main(root=p.ROOT):
    jobs, hashes, positions, audit = load(root)
    panels = {}
    for i, panel in enumerate(p.PANELS):
        panels[panel], keys = analyze(jobs, i)
    count = sum(len(x["tests"]) + len(x["strict"]) for x in panels.values())
    check(count == 2760 <= p.FAMILY, "family count")
    verdict = {}
    eligible = all(x["eligible"] for x in panels.values())
    for key in keys:
        effects = {}
        for tok in ("verb", "reply"):
            for tag, _ in SIGNS:
                prefix = "words." + key + "."
                passed = eligible and all(
                    x["tests"][prefix + tok + i + "." + tag]["pass"]
                    for x in panels.values()
                    for i in "01"
                )
                dominance = [
                    test["pass"]
                    for x in panels.values()
                    for k, test in x["tests"].items()
                    if k.startswith(prefix + "dominance." + tok)
                    and k[len(prefix + "dominance." + tok) + 2 :].startswith(tag + ".")
                ]
                check(len(dominance) == 16, "dominance")
                effects[tok + "." + tag] = {
                    "consistent": passed,
                    "dominates": passed and all(dominance),
                }
        verdict[key] = effects
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "positions": positions,
        "precision": audit,
        "count": count,
        "eligible": eligible,
        "panels": panels,
        "words": verdict,
        "selection": selection(panels),
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
