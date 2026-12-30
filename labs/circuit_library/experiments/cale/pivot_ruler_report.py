"""Reconstruct paired changes without treating repeats as independent stems."""

import json
import math

import numpy as np

from experiments.cale import pivot_cube_report as cube
from experiments.cale import pivot_ruler as p
from experiments.cale import preflight, trio_stats
from experiments.cale.causal_stats import check

r, m = cube.r, cube.m
DESC = cube.prev.prev.describe
METRICS = ("loss", "lead", "diff", "clean", "cue")


def load(root, plan, key, num, prior, validate, *, source_id=None, groups=3):
    # Both orders per frame, with one full pair audited instead of two single rows.
    calls_expected = 16 * groups
    audit = calls_expected + 2 * (64 - 1)
    hashes = {}
    name = f"pivot-{prior}.json"
    ref = r.screen.raw.read(root / name, hashes)
    check(
        hashes.pop(root.name + "/" + name) == plan.PRIOR
        and preflight.read(root / f"pivot-{key}-inputs.json") == plan.spec(),
        "prior plan",
    )
    hashes[name] = plan.PRIOR
    jobs = []
    for j in range(3):
        source = f"pivot-{num - 1 if source_id is None else source_id}/{prior}-{j}.json"
        prev = r.screen.raw.read(root / source, hashes)
        job = r.screen.raw.read(root / f"pivot-{num}/{key}-{j}.json", hashes)
        check(
            hashes[source] == ref["hashes"][source]
            and job["job"] == j
            and job["spec"] == plan.spec()
            and job["prior"] == plan.PRIOR
            and len(job["rows"]) == 8 * groups
            and r.digest(job["tokens"])
            and job["tokens"] != prev["tokens"]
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
            "trunk",
        )
        check(
            len(job["fold"]) == 38
            and all(
                calls == calls_expected
                and 0 <= fallback <= calls
                and audit - 64 * fallback <= count <= audit
                for calls, count, fallback in job["fold"]
            ),
            "packed verification",
        )
        for i, row in enumerate(job["rows"]):
            validate(row, i)
        jobs.append(job)
    check(len({j["tokens"] for j in jobs}) == 3, "distinct prompts")
    return [j["rows"] for j in jobs], hashes, [j["fold"] for j in jobs]


def validate(row, i):
    r.numbers(row["delta"], (32, 128))
    if i < 16:
        check(
            set(row) == {"scores", "measure", "delta"}
            and set(row["measure"]) == set(p.ARMS),
            "arm geometry",
        )
        for k, y in row["measure"].items():
            a = r.numbers(y, (32, 3))
            d = r.numbers(row["delta"], (32, 128))
            check(
                (a[:, :2] >= 0).all()
                and (
                    abs(a[:, 2])
                    <= np.linalg.norm(d, axis=1) * math.sqrt(2) * a[:, 1] + 1e-8
                ).all(),
                "dose geometry",
            )
            if k == "native":
                check(
                    not a[:, 1:].any()
                    and np.allclose(
                        a[:, 0], np.linalg.norm(d, axis=1), atol=1e-10, rtol=0
                    ),
                    "native length",
                )
        check(row["scores"]["zero.clean"] == row["scores"]["zero.swap"], "zero head")
    arms = p.ARMS if i < 16 else ("native",)
    check(
        set(row["scores"]) == {k + "." + mode for k in arms for mode in p.MODES},
        "scores",
    )
    for rec in row["scores"].values():
        r.screen.validate(rec)


def order(x):
    a = np.stack(x)
    check(a.shape[:2] == (3, 32), "job layout")
    return a.swapaxes(0, 1).reshape(96, *a.shape[2:])


def measure(items, words, first, panel):
    # Align randomized endpoint order to the printed panel label.
    flip = [word[-1] != panel[0] for word, _ in words]

    def col(k):
        a = order([np.asarray(it[k]).reshape(32, 2, -1) for it in items])
        a[flip] = a[flip, ::-1]
        return a

    left, right = [ord(c) - 65 for c in panel]
    targets = np.array(
        [[ord(x[0]) - 65] * 2 if first else [left, right] for x, _ in words]
    )
    val, top, letters = map(col, ("values", "top", "letters"))
    best = top[..., 0] == targets + 32
    lead = np.take_along_axis(letters, targets[..., None], axis=-1)[..., 0] - np.where(
        best, val[..., 1], val[..., 0]
    )
    check(np.array_equal(lead > 0, best & (val[..., 0] > val[..., 1])), "strict")
    return {"lead": lead, "diff": letters[..., left] - letters[..., right]}


def collect(jobs, idx, rows):
    panel = p.PANELS[idx // 8]
    words = rows[96 * (idx // 8) : 96 * (idx // 8 + 1)]
    pick = [job[idx] for job in jobs]
    first = idx % 2 == 0
    scores = {
        k: measure([row["scores"][k] for row in pick], words, first, panel)
        for k in pick[0]["scores"]
    }
    check(len(scores) == len(pick[0]["scores"]), "unique")
    report = {
        "baseline": cube.prev.prev.eligibility(scores["native.clean"]),
        "scores": DESC(scores, panel),
    }
    return report, scores


def aligned(jobs, i, rows):
    words = rows[96 * (i // 8) : 96 * (i // 8 + 1)]
    x = order([np.array(job[i]["delta"]) for job in jobs])
    x[[a[-1] != p.PANELS[i // 8][0] for a, _ in words]] *= -1
    return x


def dose(x, measurements):
    n = np.linalg.norm(x) * math.sqrt(2)
    size = {k: np.linalg.norm(y[:, 1]) for k, y in measurements.items()}
    vals = [size[k] for k in ("half", "large", "plus", "minus")]
    check(min(n, *vals) > 0, "dose")
    ratios = [w / v for v in vals[:2] for w in vals[2:]]
    cosines = [measurements[k][:, 2].sum() / (size[k] * n) for k in ("plus", "minus")]
    return {
        "ratios": ratios,
        "cosines": cosines,
        "pass": bool(
            max([abs(k - 1) for k in ratios] + list(map(abs, cosines))) <= 0.05
        ),
    }


def information(jobs):
    data = []
    signals = [aligned(jobs, i, p.pairs()) for i in range(24)]
    lens = [np.linalg.norm(x, axis=1) for x in signals]
    for i, x in enumerate(signals):
        item, scores = collect(jobs, i, p.pairs())
        item["mean_length"] = float(lens[i].mean())
        item["zero"] = int((lens[i] == 0).sum())
        if i < 16:
            measures = {
                k: order([np.array(job[i]["measure"][k]) for job in jobs])
                for k in p.ARMS
            }
            item["dose"] = dose(x, measures)
            item["achieved"] = {k: y.mean(0).tolist() for k, y in measures.items()}
            ratios = {}
            for k, j in [("clip", i), ("foreign", 16 + i % 8)]:
                ratio = np.divide(
                    lens[j ^ 2], lens[j], out=np.ones(96), where=lens[j] > 0
                )
                bound = ratio.clip(0.5, 1.5)
                ratios[k] = {
                    "clipped": int((ratio != bound).sum()),
                    "ratio": float(bound.mean()),
                    "target": float((bound * lens[i]).mean()),
                }
            item["bounded"] = ratios
        data.append((item, scores))
    axes = {}
    for j, panel in enumerate(p.PANELS):
        v = np.stack(signals[8 * j + 1 : 8 * j + 8 : 2]).mean((0, 1))
        check(np.linalg.norm(v) > 0, "trained direction")
        axes[panel] = (v / np.linalg.norm(v)).tolist()
    return data, axes


def values(scores, key, metric, index=0):
    field = "diff" if metric in ("loss", "diff") else "lead"

    def get(mode):
        return scores[f"{key}.{mode}"][field][:, index]

    x = get("clean")
    if metric in ("loss", "lead"):
        x = x - get("swap")
    return -x if index and field == "diff" else x


def grid(first, last, metric, j=0):
    if metric == "cue":
        return {
            k: values(last, k, "loss", j) - values(first, k, "loss", j) for k in p.ARMS
        }
    return {k: values(last, k, metric, j) for k in p.ARMS}


def contrasts(y, sign):
    out = {}
    eq = {}
    for a, b in zip(list(p.SWEEP)[:-1], list(p.SWEEP)[1:], strict=True):
        out["step." + b] = y[b] - y[a]
    for k in ("plus", "minus"):
        out["lower." + k] = y[k] - y["half"]
        out["upper." + k] = y["large"] - y[k]
    out["span"] = y["large"] - y["half"]
    for k in ("half", "low", "high", "large"):
        eq["curve." + k] = y[k] - (y["zero"] + p.SWEEP[k] * (y["native"] - y["zero"]))
    for k in ("length", "direction", "both", "clip", "foreign", "fixed", "whole"):
        out[k] = sign * (y["native"] - y[k])
    for k, l in (
        ("length", "direction"),
        ("length", "both"),
        ("both", "whole"),
        ("clip", "foreign"),
        ("clip", "fixed"),
    ):
        eq[k + "." + l] = out[k] - out[l]
    eq["interaction"] = out["both"] - out["length"] - out["direction"]
    for k in ("length", "clip", "fixed", "foreign"):
        out["error." + k] = abs(out[k] - out["both"])
    out.update(eq)
    check(len(out) == 31 and len(eq) == 10, "contrast count")
    result = {}
    for tag, s in cube.SIGNS:
        for k, v in out.items():
            result[k + "." + tag] = s * v
        for k, v in eq.items():
            result["equal." + k + "." + tag] = 0.05 + s * v
    return result


def sign_tests(a, b, *, family):
    stats = {}
    for tag, s in cube.SIGNS:
        rec = m.duet.sign(a, b) if s == 1 else m.duet.sign(b, a)
        stats[tag] = {**rec, "pass": rec["p"] < 0.025 / family}
    return stats


def verdict(tests, eligible, matched, donor):
    def passed(metric, names):
        return all(tests[f"{metric}.{k}"]["pass"] for k in names)

    def both(keys):
        return all(passed(metric, keys) for metric in ("loss", "cue"))

    def eq(k):
        return ["equal." + k + "." + tag for tag, _ in cube.SIGNS]

    increments = ["step." + k + ".pos" for k in list(p.SWEEP)[1:]]
    controls = [
        a + "." + b + ".pos" for a in ("upper", "lower") for b in ("plus", "minus")
    ]
    gradient = eligible and matched and both(increments + controls)
    return {
        "eligible": eligible,
        "matched": matched,
        "donor": donor,
        "gradient": gradient,
        "linear": gradient
        and both(
            [
                term
                for k in ("half", "low", "high", "large")
                for term in eq("curve." + k)
            ]
        ),
        "length": eligible and both(["length.pos", "length.direction.pos"]),
        "foreign": eligible
        and donor
        and both(["clip.pos", "foreign.pos", *eq("clip.foreign")]),
        "constant": eligible and both(["clip.pos", "fixed.pos", *eq("clip.fixed")]),
    }


def analyze(data, panel, frame):
    first, last = [data[8 * panel + frame + i][1] for i in (0, 1)]
    _, word, _ = p.FRAMES[frame]
    terms = {}
    obs = {}
    for metric in METRICS:
        for j, subject in enumerate(("J", "partner")):
            y = grid(first, last, metric, j)
            obs[subject + "." + metric] = {k: float(x.mean()) for k, x in y.items()}
            if j == 0:
                for k, v in contrasts(y, 1 if word == "Reply" else -1).items():
                    terms[f"{metric}.{k}.margin"] = (v, 0)
    strict = {}
    for key, scores in (("first", first), ("last", last)):
        for k in p.ARMS[1:]:
            x, y = (scores[i + ".clean"]["lead"][:, 0] > 0 for i in ("native", k))
            for tag, t in sign_tests(x, y, family=p.FAMILY).items():
                strict[f"{key}.{k}.{tag}"] = t
    tests = {
        k.removesuffix(".margin"): v
        for k, v in trio_stats.evaluate(terms, family=p.FAMILY).items()
    }

    def items(i):
        return [data[8 * i + q][0] for q in range(frame // 4 * 4, frame // 4 * 4 + 4)]

    def eligible(i):
        return all(x["baseline"]["eligible"] for x in items(i))

    decision = verdict(
        tests,
        eligible(panel),
        all(x["dose"]["pass"] for x in items(panel)),
        eligible(2),
    )
    return {"values": obs, "tests": tests, "strict": strict, "verdict": decision}


def main(root=p.ROOT):
    jobs, hashes, fold = load(root, p, "ruler", 403, "twin", validate)
    data, axes = information(jobs)
    frames = {
        panel + "." + ".".join(frame): data[8 * i + j][0]
        for i, panel in enumerate(p.PANELS)
        for j, frame in enumerate(p.FRAMES)
    }
    cells = {
        panel + "." + ".".join(p.FRAMES[j][:2]): analyze(data, i, j)
        for i, panel in enumerate(p.PANELS[:2])
        for j in range(0, 8, 2)
    }
    n = sum(len(v[k]) for v in cells.values() for k in ("tests", "strict"))
    check(n == 3728 <= p.FAMILY, "family")
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "count": n,
        "fold": fold,
        "frames": frames,
        "axes": axes,
        "cells": cells,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
