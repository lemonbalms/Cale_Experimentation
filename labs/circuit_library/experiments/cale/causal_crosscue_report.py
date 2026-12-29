"""Directional transfer on a fixed last-minus-first axis in a fully crossed design."""

from itertools import combinations

import numpy as np

from experiments.cale import causal_compass_report as records
from experiments.cale import causal_crosscue as p
from experiments.cale import causal_flow_report as route
from experiments.cale import causal_suffix_report as cue
from experiments.cale.causal_stats import check

FROZEN = "0eae0bc817c436de083980419194258fe1b319aa8be9888d9c5732f94332aec8"
KEYS = p.fit.KEYS
FACTORS = {"side": 1, "rank": 2, "answer": 3}
N = 16


def read(out, module, frozen, errors):
    raw = p.basis.fit(out.parent / p.fit.NAME)
    check(p.basis.prior.digest(raw) == p.DIGEST, "unexpected fit")
    rows, scores, logs, meta = records.read(out, module, frozen, errors)
    by_id = {r["id"]: r for r in rows}
    for diag in logs:
        g = [by_id[k] for k in diag["ids"]]
        check(
            diag["tokens"] == module.RULES["tokens"] and diag["basis"] == p.DIGEST,
            "wrong source",
        )
        check(
            all(d[:2] == [25, 28] for d in diag["offsets"]), "direction or rank offset"
        )
        check(
            [p.fit.label(r) for r in g] == list(KEYS)
            and all(r["suffix"] == diag["suffix"] for r in g),
            "receiver label",
        )
    return (
        rows,
        scores,
        logs,
        meta | {"fit": p.DIGEST, "tokens": module.RULES["tokens"]},
    )


def counts(rows, scores):
    check(len(rows) == 768, "incomplete design")
    order = np.array([[r["options"].index(x) for x in r["list"]] for r in rows])
    check(
        all(
            (r["block"], r["style"], r["suffix"], p.fit.label(r))
            == (i // 16, 2 * (i // 8 % 2), i // 4 % 2, KEYS[i % 4])
            for i, r in enumerate(rows)
        ),
        "invalid receiver order",
    )
    gaps = {}
    wins = {}
    for arm, data in scores.items():
        z = np.array([data[r["id"]] for r in rows], dtype=np.float64)
        x = np.take_along_axis(z, order, axis=1)
        top = x.max(1, keepdims=True)
        gaps[arm] = (x[:, 3] - x[:, 0]).reshape(48, 2, 2, 4)
        wins[arm] = np.where((x == top).sum(1) == 1, x.argmax(1), 4).reshape(
            48, 2, 2, 4
        )
    return gaps, wins


def position_counts(wins):
    return {
        k: np.stack([(x == j).sum(0) for j in range(5)], axis=-1).tolist()
        for k, x in wins.items()
    }


def orient(donor):
    return 1 if donor in (0, 3) else -1


def interval(v):
    return records.joint.interval(v, N)


def verdict(movements, donor, native):
    sign = orient(donor)
    reference = interval(sign * native[:, donor])
    candidates = {}
    for i, k in enumerate(KEYS):
        x, a, b = (d[:, i] for d in movements)
        compare = cue.tests(
            {
                "signed": sign * x,
                "net_a": sign * x - abs(a),
                "net_b": sign * x - abs(b),
            },
            N,
        )
        candidates[k] = compare | {"physical": interval(x)}
    eligible = reference["passes"] and candidates[KEYS[donor]]["passes"]
    others = {key: donor ^ bit for key, bit in FACTORS.items()}
    answers = {}
    y = sign * movements[0]
    for label, winner in others.items():
        diffs = {
            name: y[:, winner] - y[:, other]
            for name, other in others.items()
            if name != label
        }
        compare = cue.tests(diffs, N)
        good = compare["passes"] and candidates[KEYS[winner]]["passes"]
        answers[label] = {
            "receiver": KEYS[winner],
            "contrasts": compare,
            "cross": good,
            "passes": eligible and good,
        }
    bounds = {
        f"{KEYS[a]}_{KEYS[b]}": interval(y[:, a] - y[:, b])
        for a, b in combinations(range(4), 2)
    }
    uniform = all(
        max(abs(x) for x in [*t["ci"], *t["panels"]]) < 1 for t in bounds.values()
    )
    uniform &= all(t["passes"] for t in candidates.values())
    answers["bias"] = {
        "bounds": bounds,
        "cross": uniform,
        "passes": eligible and uniform,
    }
    return {
        "native": reference,
        "eligible": eligible,
        "responses": candidates,
        "predictions": answers,
    }


def strict(wins, donor):
    target = 3 if orient(donor) > 0 else 0

    def ids(name, swapped):
        goal = target if swapped else 3 - target
        return (wins[name][:, :, 0, :] == goal) & (wins[name][:, :, 1, :] == 3 - goal)

    raw = ids("base", False)
    conditions = [raw]
    for scale in p.SCALES:
        name = scale + "_" + KEYS[donor]
        conditions.extend(
            (ids(name, True), ids(name + "_a", False), ids(name + "_b", False))
        )
    both = np.logical_and.reduce(conditions)
    result = {}
    for i, key in enumerate(KEYS):
        by_ending = [{"lists": route.numbers(both[:, e, i])} for e in range(2)]
        result[key] = {
            "initial": raw[:, :, i].sum(0).tolist(),
            "ends": by_ending,
            **route.intersection(by_ending),
        }
    return result


def study(gaps, wins, donor):
    cells = {}
    for e, name in enumerate(route.ENDINGS):
        change = gaps["base"][:, e, 1] - gaps["base"][:, e, 0]
        for s, part in enumerate(("add", "subtract")):
            for scale in p.SCALES:
                arm = scale + "_" + KEYS[donor]
                moves = [
                    (1 - 2 * s) * (gaps[arm + tail][:, e, s] - gaps["base"][:, e, s])
                    for tail in ("", "_a", "_b")
                ]
                cells[f"{name}_{part}_{scale}"] = verdict(moves, donor, change)

    def tally(k):
        return {
            key: sum(v["predictions"][key][k] for v in cells.values())
            for key in (*FACTORS, "bias")
        }

    return {
        "eligible": sum(v["eligible"] for v in cells.values()),
        "cross": tally("cross"),
        "passed": tally("passes"),
        "strict": strict(wins, donor),
        "cells": cells,
    }


def report(out, module=p, frozen=FROZEN):
    rows, scores, logs, meta = read(out, module, frozen, p.CONTROLS)
    native = cue.native(rows, scores["base"], "original")
    norms = {key: np.array([d[key + "_norm"] for d in logs]) for key in p.EDITS}
    check(
        all(
            n.shape == (192, 4) and np.isfinite(n).all() and n.min() > 0
            for n in norms.values()
        ),
        "norm trace",
    )
    lengths = {k: [float(n.min()), float(n.max())] for k, n in norms.items()}
    gaps, wins = counts(rows, scores)
    results = {k: study(gaps, wins, i) for i, k in enumerate(KEYS)}
    passed = {
        k: [n for n, v in d["passed"].items() if v == 8] for k, d in results.items()
    }
    return meta | {
        "native": native,
        "lengths": lengths,
        "positions": position_counts(wins),
        "donors": results,
        "full": passed,
    }


if __name__ == "__main__":
    p.basis.prior.cli.main(p.NAME, report)
