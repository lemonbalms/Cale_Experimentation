"""Reconstruct every head edit from individual scores with frozen assignment and gates."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_arrow as p
from experiments.cale import pivot_ruler_report as base
from experiments.cale import trio_stats
from experiments.cale.causal_stats import check

NATIVE = "native.clean"
FULL = "native.swap"


def validate_gram(values, shape):
    d = base.r.numbers(values, shape + (3, 3))
    check(
        np.allclose(d, d.swapaxes(-1, -2), rtol=0, atol=1e-11)
        and (np.diagonal(d, axis1=-2, axis2=-1) >= 0).all()
        and np.linalg.eigvalsh(d).min() >= -1e-10,
        "gram",
    )
    return d


def validate(row, i):
    check(
        set(row) == {"scores", "decomposition", "turns", "probes"}
        and set(row["scores"]) == set(p.ARMS),
        "407 arms",
    )
    for v in row["scores"].values():
        base.r.screen.validate(v)
    x = base.r.numbers(row["decomposition"], (64, 4))
    check(
        (x[:, 0] >= x[:, 1] ** 2 - 1e-10).all()
        and (x[:, 2:] >= 0).all()
        and np.allclose(
            x[::2], x[1::2, [0, 1, 3, 2]] * [1, -1, 1, 1], atol=1e-10, rtol=0
        ),
        "complementary halves",
    )
    d = validate_gram(row["turns"], (64, 2))
    check(
        np.array_equal(d[::2, 0], d[1::2, 1]) and np.array_equal(d[::2, 1], d[1::2, 0]),
        "both contexts",
    )
    check(
        (abs(np.sqrt(d[:, :, 0, 0]) - abs(x[:, 1:2])) <= x[:, 2:] + 1e-10).all(),
        "rounded projection",
    )
    validate_gram(row["probes"], (64, 2))


def dose(g, unit=False):
    n = np.sqrt(np.diagonal(g, axis1=-2, axis2=-1))
    denom = n[..., 0:1] * n[..., 1:]
    valid = (n > 0).all(-1)
    z = np.divide(g[..., 0, 1:], denom, out=np.zeros_like(denom), where=denom > 0)
    if not unit:
        n = np.divide(
            n[..., 1:], n[..., :1], out=np.zeros_like(denom), where=n[..., :1] > 0
        )
    error = abs(n - 1).max(-1)
    angle = abs(z).max(-1)
    return {
        "matched": bool((valid & (error <= 0.05) & (angle <= 0.05)).all()),
        "misses": int((~valid | (error > 0.05) | (angle > 0.05)).sum()),
        "zeros": int((~valid).sum()),
        "total": int(valid.size),
        "max_length_error": float(error.max()),
        "max_abs_cosine": float(angle.max()),
    }


def turns(d):
    # Stem order interleaves the three workers. Keep endings and edit sites separate.
    pooled = d.reshape(32, 3, *d.shape[1:]).sum(0)
    return {"group": dose(pooled), "individual": dose(d)}


def collect(jobs, i, plan=p, diagnose=None):
    panel = plan.PANELS[i // 8]
    words = plan.pairs()[i // 8 * 96 : (i // 8 + 1) * 96]
    rows = [job[i] for job in jobs]
    flip = [x[-1] != panel[0] for x, y in words]

    def align(xs):
        a = base.order([np.asarray(x).reshape(32, 2, *np.shape(x)[1:]) for x in xs])
        a[flip] = a[flip, ::-1]
        return a

    scores = {}
    for label in plan.ARMS:
        series = [row["scores"][label] for row in rows]
        scores[label] = base.measure(series, words, i % 2 == 0, panel)
        letters = align([z["letters"] for z in series])
        scores[label]["bd"] = letters[..., 1] - letters[..., 3]
    record = {
        "baseline": base.cube.prev.prev.eligibility(scores[NATIVE]),
        "scores": base.DESC(scores, panel),
    }

    def field(k, sub=None):
        return align([v[k] if sub is None else v[k][sub] for v in rows])

    if diagnose is not None:
        record.update(diagnose(field))
        if "decomposition" not in rows[0]:
            return record, scores
    d = field("decomposition")
    check(d[:, :, 0].sum() > 0, "paired signal")
    diag = turns(field("turns"))
    return {
        **record,
        "turns": diag,
        "probes": dose(field("probes"), unit=True),
        "energy": float(np.square(d[:, :, 1]).sum() / d[:, :, 0].sum()),
        "signed": float(-d[:, 0, 1].mean()),
        "max_roundoff": float(d[:, :, 2:].max()),
    }, scores


def at(pair, m, j):
    def val(frame, k):
        field = "lead" if m == "lead" else "diff"
        a = frame[k][field][:, j]
        return -a if field == "diff" and j == 1 else a

    def loss(f, k):
        return val(f, NATIVE) - val(f, k)

    return {
        k: loss(pair[1], k) - (loss(pair[0], k) if m == "cue" else 0.0) for k in pair[0]
    }


def stop_tests(pair, j, plan):
    strict = {}
    for frame, cue in zip(pair, ("first", "last"), strict=True):
        original = frame[NATIVE]["lead"][:, j] > 0
        for arm in plan.ARMS[1:]:
            for sign, e in base.sign_tests(
                original, frame[arm]["lead"][:, j] > 0, family=plan.FAMILY
            ).items():
                strict[f"{cue}.{arm}.{sign}"] = e
    return strict


def assess(terms, family):
    rows = trio_stats.evaluate(
        {key + ".margin": (x, 0) for key, x in terms.items()}, family=family
    )
    return {k.removesuffix(".margin"): v for k, v in rows.items()}


def split_terms(y):
    a, b, z = y["axis"], y["rest"], y[FULL]
    d = {
        "whole": z,
        "axis": a,
        "back": z - b,
        "dominance": a - b,
        "front_plus": a - y["plus"],
        "front_minus": a - y["minus"],
        "back_plus": y["back_plus"] - b,
        "back_minus": y["back_minus"] - b,
        "retained": a - 0.8 * z,
        "bound_hi": 0.2 * z - b,
        "bound_lo": 0.2 * z + b,
    }
    for tag, s in (("pos", 1), ("neg", -1)):
        d["eq_axis_" + tag] = 0.05 + s * (a - z)
        d["eq_rest_" + tag] = 0.05 + s * b
        d["interaction_" + tag] = s * (z - a - b)
    return d


def reader_terms(frame, j):
    def diff(a, b, key="bd"):
        return frame[a][key][:, j] - frame[b][key][:, j]

    u = diff("B", "D")
    out = {"response": u}
    for name in ("common", "random"):
        v = diff(name + "_plus", name + "_minus")
        out[name + "_pos"] = u - v
        out[name + "_neg"] = u + v
    return out, diff("B", "D", "diff")


def passed(terms, keys):
    return all(terms[k]["pass"] for k in keys)


def decide(t, eligible, matched, transfer, groups):
    def ok(metrics, criteria):
        return passed(t, [m + "." + k for m in metrics for k in criteria])

    primary = ("loss", "cue")
    keys = (
        "whole",
        "axis",
        "back",
        "dominance",
        "front_plus",
        "front_minus",
        "back_plus",
        "back_minus",
    )
    capture = eligible and matched and ok(primary, keys)
    return {
        "last": eligible and matched and ok(["loss"], keys),
        "capture": capture,
        "relative": capture and ok(primary, ["retained", "bound_hi", "bound_lo"]),
        "equivalent": capture
        and ok(primary, ["eq_axis_pos", "eq_axis_neg", "eq_rest_pos", "eq_rest_neg"]),
        "specific": capture and groups and ok(primary, ["JE", "AC"]),
        "lead": eligible and matched and ok(["lead"], keys),
        **{
            "reader_" + m: eligible
            and transfer
            and ok(
                [m],
                ["response", "common_pos", "common_neg", "random_pos", "random_neg"],
            )
            for m in ("first", "last")
        },
    }


def analyze(rows, group, frame, j, plan=p):
    def pair(g):
        return [rows[g * 8 + frame + i][1] for i in range(2)]

    def valid(g, key):
        start = 8 * g + 4 * (frame // 4)
        return all(key(rows[i][0]) for i in range(start, start + 4))

    def eligible(x):
        return x["baseline"]["eligible"]

    def matched(x):
        return x["turns"]["group"]["matched"]

    def probes(x):
        return x["probes"]["matched"]

    y = pair(group)
    terms = {}
    means = {}
    for m in ("loss", "cue", "lead"):
        changes = at(y, m, j)
        means[m] = {k: float(v.mean()) for k, v in changes.items()}
        tests = split_terms(changes)
        if group == 0:
            for n, k in [(1, "JE"), (2, "AC")]:
                tests[k] = changes["axis"] - at(pair(n), m, j)["axis"]
        terms.update({m + "." + k: v for k, v in tests.items()})
    for i, q in enumerate(("first", "last")):
        tests, own = reader_terms(y[i], j)
        if group == 0:
            for n, k in [(1, "JE"), (2, "AC")]:
                _, other = reader_terms(pair(n)[i], j)
                for tag, s in (("pos", 1), ("neg", -1)):
                    tests[k + "_" + tag] = own + s * other
        terms.update({q + "." + k: v for k, v in tests.items()})
    tests = assess(terms, plan.FAMILY)
    gates = {
        "eligible": valid(group, eligible),
        "matched": valid(group, matched),
        "transfer": valid(group, probes),
        "groups": group == 0
        and all(valid(n, eligible) and valid(n, matched) for n in (1, 2)),
    }
    verdict = decide(tests, **gates)
    if group == 0:
        verdict["reader_specific"] = all(
            verdict["reader_" + q]
            and passed(
                tests,
                [q + "." + k + "_" + s for k in ("JE", "AC") for s in ("pos", "neg")],
            )
            for q in ("first", "last")
        ) and all(valid(n, eligible) and valid(n, probes) for n in (1, 2))
    return {
        "means": means,
        "tests": tests,
        "strict": stop_tests(y, j, plan),
        "gates": gates,
        "verdict": verdict,
    }


def replay(
    root, plan, name, num, validate_row, analysis, count_expected, diagnose=None
):
    jobs, hashes, fold = base.load(
        root, plan, name, num, "lattice", validate_row, source_id=406
    )
    axis = "pivot-ruler.json"
    hashes[axis] = hashlib.sha256((root / axis).read_bytes()).hexdigest()
    check(hashes[axis] == plan.AXES, "source directions")
    rows = [collect(jobs, i, plan, diagnose) for i in range(24)]
    frames = {
        panel + "." + ".".join(key): rows[8 * g + i][0]
        for g, panel in enumerate(plan.PANELS)
        for i, key in enumerate(plan.FRAMES)
    }
    cells = {
        ".".join((panel, *plan.FRAMES[f][:2], letter)): analysis(rows, g, f, j)
        for g, panel in enumerate(plan.PANELS)
        for f in range(0, 8, 2)
        for j, letter in enumerate(panel)
    }
    count = sum(len(cell[k]) for cell in cells.values() for k in ("tests", "strict"))
    check(count == count_expected <= plan.FAMILY, "test count")
    return {
        "spec": plan.spec(),
        "hashes": hashes,
        "fold": fold,
        "count": count,
        "frames": frames,
        "cells": cells,
    }


def main(root=p.ROOT):
    return replay(root, p, "arrow", 407, validate, analyze, 2824)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
