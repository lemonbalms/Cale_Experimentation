"""Reconstruct strict transfer to the peer and recovery at fixed residual edges."""

import json

import numpy as np

from experiments.cale import pivot_arrow_report as r
from experiments.cale import pivot_duet_report, pivot_kernel_report
from experiments.cale import pivot_strand as p
from experiments.cale.causal_stats import check

N, F = p.NATIVE, p.FULL


def coverage(row, plan):
    check(
        tuple(row["scores"]) == plan.ARMS and set(row["turns"]) == set(plan.CONTROLS),
        "arm coverage",
    )
    for batch in row["scores"].values():
        r.base.r.screen.validate(batch)
    for v in row["turns"].values():
        r.validate_gram(v, (64,))


def validate(row, i):
    check(set(row) == {"calibration", "turns", "scores"}, "strand schema")
    coverage(row, p)
    if p.FRAMES[i % 8] == ("copy", "Reply", "last"):
        x = r.base.r.numbers(row["calibration"], (8192,))
        check(np.linalg.norm(x) > 0, "calibration sum")
    else:
        check(row["calibration"] is None, "calibration frame")


def collect(jobs, i, plan):
    def diagnose(field):
        return {"controls": {k: r.turns(field("turns", k)) for k in plan.CONTROLS}}

    desc, scores = r.collect(jobs, i, plan, diagnose)
    panel = plan.PANELS[i // 8]
    words = plan.pairs()[96 * (i // 8) : 96 * (i // 8 + 1)]
    flip = [x[-1] != panel[0] for x, y in words]

    def aligned(k, name):
        x = r.base.order(
            [np.asarray(job[i]["scores"][k][name]).reshape(32, 2, -1) for job in jobs]
        )
        x[flip] = x[flip, ::-1]
        return x

    orig = scores[N]["lead"] > 0
    for k in plan.ARMS:
        top = aligned(k, "top")[..., 0]
        values = aligned(k, "values")
        strict = values[..., 0] > values[..., 1]
        donor = strict & (top == [ord(v) - 33 for v in panel[::-1]])
        correct = scores[k]["lead"] > 0
        check(not (donor & correct).any(), "distinct labels")
        switch = orig & donor
        scores[k].update(T=switch, C=correct)
        for j, ch in enumerate(panel):
            rec = desc["scores"][k][ch]
            rec.update(
                donor=int(donor[:, j].sum()),
                T=int(switch[:, j].sum()),
                kept=int((correct & orig)[:, j].sum()),
                top_ties=int((~strict[:, j]).sum()),
            )
    return desc, scores


def sign(a, b, family):
    check(
        a.shape == b.shape == (96,) and a.dtype == b.dtype == bool,
        "paired observations",
    )
    rec = pivot_duet_report.sign(a, b)
    blocks = (a.astype(int) - b).reshape(4, 24).sum(1).tolist()
    return {
        **rec,
        "blocks": blocks,
        "pass": rec["p"] < 0.025 / family and min(blocks) > 0,
    }


def tests(pair, j, plan):
    first, last = pair

    def t(k):
        return last[k]["T"][:, j]

    def c(k):
        return last[k]["C"][:, j]

    def compare(x, y):
        return sign(x, y, plan.FAMILY)

    def primary(k, omit=None, back=None):
        front = {
            "aboveZero": compare(t(k), t(N)),
            "aboveFirst": compare(t(k), first[k]["T"][:, j]),
            "loss": compare(c(N), c(k)),
        }
        for s in p.SENSES:
            front[s] = compare(t(k), t(k + "." + s))
        saved = {}
        if omit is not None:
            saved = {"drop": compare(t(F), t(omit)), "correct": compare(c(omit), c(F))}
            for s in p.SENSES:
                saved[s] = compare(t(back + "." + s), t(omit))
        return {"forward": front, "reverse": saved}

    main = {
        F: primary(F),
        **{name: primary(*probe) for name, probe in plan.PROBES.items()},
    }
    secondary = {}
    for cue, frame in zip(("first", "last"), pair, strict=True):
        for k in plan.ARMS[1:]:
            for v in ("C", "T"):
                x, y = frame[N][v][:, j], frame[k][v][:, j]
                secondary[cue + "." + k + "." + v] = {
                    "loss": compare(x, y),
                    "gain": compare(y, x),
                }
    return main, secondary


def decide(main, controls, eligible, first, j, plan):
    verdict = {}
    for key, parts in main.items():
        arm, _, back = plan.PROBES.get(key, (F, None, None))

        def passed(k, parts=parts):
            return all(test["pass"] for test in parts[k].values())

        old = first[N]["C"][:, j]
        keep = int((old & first[arm]["C"][:, j]).sum()) >= 0.95 * old.sum()
        valid = eligible and (key == F or verdict[F]["pass"])
        forward = valid and controls[arm] and passed("forward") and keep
        reverse = back is not None and valid and controls[back] and passed("reverse")
        verdict[key] = {
            "kept": bool(keep),
            "forward": bool(forward),
            "reverse": bool(reverse),
            "pass": bool(forward and (key == F or reverse)),
        }
    return verdict


def allocation(pair, j):
    gap = r.at(pair, "loss", j)
    out = {}
    for label, metric in (
        ("T", lambda k: pair[1][k]["T"][:, j].astype(float)),
        ("loss", lambda k: gap[k]),
    ):
        parts = pivot_kernel_report.contributions(
            {i: metric(str(i) if i else N) for i in range(16)}
        )
        out[label] = [float(v.mean()) for v in parts.values()]
    return out


def analyze(jobs, plan):
    rows = [collect(jobs, i, plan) for i in range(24)]
    frames = {}
    cells = {}
    count = 0
    for i, (d, _) in enumerate(rows):
        panel = plan.PANELS[i // 8]
        verb, word, cue = plan.FRAMES[i % 8]
        key = f"{panel}.{verb}.{word}"
        frames[key + "." + cue] = d
        if cue == "first":
            continue
        group = [x for x, _ in rows[i // 4 * 4 : i // 4 * 4 + 4]]
        eligible = all(x["baseline"]["eligible"] for x in group)
        controls = {
            k: all(x["controls"][k]["group"]["matched"] for x in group)
            for k in plan.CONTROLS
        }
        pair = [v for _, v in rows[i - 1 : i + 1]]
        for j, ch in enumerate(panel):
            main, secondary = tests(pair, j, plan)
            count += sum(len(v) for arm in main.values() for v in arm.values()) + sum(
                map(len, secondary.values())
            )
            cell = {
                "eligible": eligible,
                "controls": controls,
                "tests": main,
                "secondary": secondary,
                "verdict": decide(main, controls, eligible, pair[0], j, plan),
            }
            if plan is p:
                cell["allocation"] = allocation(pair, j)
            cells[key + "." + ch] = cell
    check(
        count
        == 24 * (5 + 9 * len(plan.PROBES) + 8 * (len(plan.ARMS) - 1))
        <= plan.FAMILY,
        "test budget",
    )
    return {"spec": plan.spec(), "frames": frames, "cells": cells, "count": count}


def main(root=p.ROOT):
    jobs, hashes, fold = r.base.load(
        root, p, "strand", 414, "lattice", validate, source_id=406
    )
    result = analyze(jobs, p)
    check(result["count"] == 7320, "414 tests")
    return {**result, "hashes": hashes, "fold": fold}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
