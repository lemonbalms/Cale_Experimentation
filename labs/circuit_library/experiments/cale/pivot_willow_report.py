"""Separate conditional operand effects, weight transfer, and layer 39 mediation."""

import json

import numpy as np

from experiments.cale import pivot_grove_report as prev
from experiments.cale import pivot_willow as p
from experiments.cale import pivot_willow_data as d
from experiments.cale.causal_stats import check


def cell(f, k, j, name):
    return f["arms"][k][name][j]


def delta(f, k, j, name, base="15", metric="gap"):
    return cell(f, k, j, base)[metric] - cell(f, k, j, name)[metric]


def mean(x):
    return x.mean(0).tolist()


def rms(x):
    return np.sqrt(np.mean(x * x, axis=0)).tolist()


def describe(arms):
    return {
        k: {
            "C": v["C"].sum(0).tolist(),
            "T": v["T"].sum(0).tolist(),
            "gap": mean(v["gap"]),
            "lead": mean(v["lead"]),
        }
        for k, v in arms.items()
    }


def validity(pair, k):
    return all(
        x["eligibility"]["eligible"] and x["controls"][k]["input"]["valid"]
        for x in pair
    )


def preserved(frame, arms):
    n = frame["native"]["correct"][:, 1].sum()
    return bool(n and all(v["C"][:, 1].sum() >= 0.95 * n for v in arms))


def signs(values):
    """Descriptive readout set on 440: negative for X and positive for Y, ties abstain."""
    gate, up, _, product = values.transpose(2, 0, 1)
    side = np.array([-1, 1])
    return {
        "negative": (up < 0).sum(0).tolist(),
        "positive": (up > 0).sum(0).tolist(),
        "zero": (up == 0).sum(0).tolist(),
        "correct": (up * side > 0).sum(0).tolist(),
        "product_correct": (product * side > 0).sum(0).tolist(),
        "gate_positive": (gate > 0).sum(0).tolist(),
    }


def responses(frame, k):
    a, b = (frame["responses"][s] for s in (p.NATIVE, k))
    t = prev.Family()
    change = {m: b[m] - a[m] for m in a}
    original = change["original"]
    result = {}
    for name, z in change.items():
        result[name] = {
            "mean": mean(z),
            "rms": rms(z),
            "native_drift": rms(a[name] - a["original"]),
            "native_sign": signs(a[name]),
            "changed_sign": signs(b[name]),
            "flip": (a[name][:, :, 1] * b[name][:, :, 1] < 0).sum(0).tolist(),
        }
    passed = {}
    for col, label in enumerate(("gate", "up", "act", "product")):
        tests = []
        for mode in ("original", "plus", "minus"):
            tests.append(
                t.test(
                    label + "." + mode,
                    abs(change[mode][:, 1, col]),
                    abs(change["shield"][:, 1, col]),
                )
            )
        passed[label] = all(tests)
    return {
        "data": result,
        "tests": t.tests,
        "suppressed": passed,
        "base": mean(a["original"]),
        "moved": mean(a["original"] + original),
    }


def weights(pair, k, j, part, valid_geom, signal):
    last, first = pair
    label = "shield." + part

    def change(f, mode):
        name = mode + "." + part
        return delta(f, k, j, name) - delta(f, p.NATIVE, j, name)

    y = change(last, "shield")
    t = prev.Family()
    req = [t.both("loss", y[:, 1], 0)]
    for mode in ("plus", "minus"):
        req.append(t.test(mode, y[:, 1], change(last, mode)[:, 1]))
    req.append(t.test("first", y[:, 1], change(first, "shield")[:, 1]))
    t.both("raw", delta(last, k, j, label)[:, 1], 0)
    t.both("plain", change(last, "plain")[:, 1], 0)
    t.both("asymmetry", y[:, 1], y[:, 0])
    t.both(
        "correct", cell(last, k, j, "15")["C"][:, 1], cell(last, k, j, label)["C"][:, 1]
    )
    good = (
        validity(pair, k)
        and valid_geom
        and preserved(first, [cell(first, k, j, z) for z in (label, "15")])
        and all(preserved(v, [cell(v, p.NATIVE, j, label)]) for v in pair)
    )
    return {
        "adjusted": {m: mean(change(last, m)) for m in p.MODES},
        "first": mean(change(first, "shield")),
        "raw": mean(delta(last, k, j, label)),
        "valid": good,
        "positive": bool(good and signal and all(req)),
        "tests": t.tests,
    }


def group(pair, bd, k, j, who):
    last, first = pair
    key = "drop." + who
    final = cell(last, k, j, "15")
    start = cell(last, k, j, key)
    y = delta(last, k, j, key)
    controls = {"first": delta(first, k, j, key)}
    for side in p.SUFFIXES[1:]:
        controls["input" + side] = delta(last, k + side, j, key)
        controls["write" + side] = delta(last, k, j, key + side)
    if who == "one":
        controls["other"] = delta(last, k, j, "drop.other")
    t = prev.Family()
    conditions = [t.both("loss", y[:, 1], 0)]
    for n, q in controls.items():
        conditions.append(t.test(n, y[:, 1], q[:, 1]))
    if bd is not None:
        t.both("BD", y[:, 1], delta(bd, k, j, key)[:, 1])
    t.both("difference", y[:, 1], y[:, 0])
    t.both("reversal", start["T"][:, 1], final["T"][:, 1])
    t.both("correct", final["C"][:, 1], start["C"][:, 1])
    alone = delta(last, k, j, "value", "keep." + who)
    t.both("alone", alone[:, 1], 0)
    ok = validity(pair, k) and all(
        f["controls"][k]["remove"][key]["group"]["matched"] for f in pair
    )
    ok = ok and preserved(first, [cell(first, k, j, z) for z in ("15", key)])
    return {
        "loss": mean(y),
        "alone": mean(alone),
        "controls": {n: mean(q) for n, q in controls.items()},
        "valid": bool(ok),
        "selective": bool(ok and all(conditions)),
        "tests": t.tests,
        "recovery": prev.transitions(start, final),
        "reinsertion": prev.transitions(
            cell(last, k, j, "value"), cell(last, k, j, "keep." + who)
        ),
    }


def interaction(a, b, c, d):
    # Per-item table 00,10,01,11. The last term is the joint departure from additivity.
    return {
        "first": b - a,
        "second": c - a,
        "first_given_second": d - c,
        "second_given_first": d - b,
        "joint": d - a,
        "interaction": d - b - c + a,
    }


def contrast(records):
    t = prev.Family()
    for name, y in records.items():
        t.both(name, y[:, 1], 0)
    return {"changes": {k: mean(v) for k, v in records.items()}, "tests": t.tests}


def factorial(last, k, j):
    def gap(name):
        return cell(last, k, j, name)["gap"]

    a = interaction(*(gap(n) for n in ("drop.eight", "drop.seven", "drop.one", "15")))
    b = interaction(
        *(gap(n) for n in ("value", "keep.one", "keep.seven", "keep.eight"))
    )
    return {
        "others_changed": contrast(a),
        "others_native": contrast(b),
        "operands": contrast(
            interaction(*(gap(n) for n in ("drop.one", "clamp.up", "clamp.gate", "15")))
        ),
    }


def paths(last, k):
    def series(tag, metric="gap"):
        return [v[metric] for v in last["arms"][k][tag]]

    y = series("15")
    z = series("drop.one")
    a = [i - j for i, j in zip(y, z, strict=True)]
    leads = [
        i - j
        for i, j in zip(series("15", "lead"), series("drop.one", "lead"), strict=True)
    ]
    return {
        name: contrast(interaction(*values))
        for name, values in (
            ("initial", y),
            ("removed", z),
            ("loss", a),
            ("lead_loss", leads),
        )
    }


def margins(last, k):
    def pick(name, key):
        return np.stack([cell(last, k, j, name)[key][:, 1] for j in (0, 3)], axis=1)

    a, b = pick("15", "gap"), pick("drop.one", "gap")
    native = last["native"]["correct"][:, 1]
    close = native & (abs(a[:, 0] - a[:, 1]) <= 0.25)
    y = a - b
    m = (a[:, 0] + a[:, 1])[:, None] / 2
    t = prev.Family()
    for key, v in (
        ("change", y),
        ("before", a),
        ("after", b),
        ("rival", pick("drop.one", "T")),
        ("fixed", y > 1.5),
        ("average", (m > 0) & (y > m)),
    ):
        t.both(key, v[:, 1], v[:, 0])

    def describe_set(sel):
        count = int(sel.sum())

        def avg(v):
            return mean(v[sel]) if count else None

        def total(v):
            return v[sel].sum(0).tolist()

        return {
            "count": count,
            "enough": count >= 24,
            "before": avg(a),
            "after": avg(b),
            "change": avg(y),
            "lead": avg(pick("15", "lead")),
            "rival": total(pick("drop.one", "T")),
            "baseline_rival": total(pick("15", "T")),
            "lost": total(pick("15", "C") & pick("drop.one", "T")),
            "fixed": total(y > 1.5),
            "average": total((m > 0) & (y > m)),
        }

    return {
        "native": describe_set(native),
        "matched": describe_set(close),
        "tests": t.tests,
    }


def main(root=p.ROOT):
    jobs, meta = d.load(root)
    frames = {}
    for q in range(1, 8, 2):
        bd = None
        for group_idx in range(3):
            i = q + 8 * group_idx
            pair = [d.align(jobs, n) for n in (i, i - 1)]
            last, first = pair
            frame = {}
            for cue, f in zip(("last", "first"), pair, strict=True):
                frame[cue] = {
                    "base": f["eligibility"],
                    "controls": f["controls"],
                    "native": {
                        path: describe(
                            {a: v[j] for a, v in f["arms"][p.NATIVE].items()}
                        )
                        for j, path in enumerate(p.PATHS)
                    },
                }
            for k in p.LEVELS:
                signal = responses(last, k)
                analysis = {
                    "responses": signal,
                    "first": responses(first, k),
                    "paths": paths(last, k),
                    "margins": margins(last, k),
                }
                valid = meta["edits"]["valid"]
                for j, path in enumerate(p.PATHS):
                    verdict = {
                        part: weights(pair, k, j, part, ok, signal["suppressed"][axis])
                        for part, ok, axis in zip(
                            p.PARTS,
                            (*valid, all(valid)),
                            ("gate", "up", "product"),
                            strict=True,
                        )
                    }
                    analysis[path] = {
                        "weights": verdict,
                        "groups": {
                            who: group(pair, bd, k, j, who) for who in ("one", "seven")
                        },
                        "factorial": factorial(last, k, j),
                        "choices": {
                            cue: describe({a: v[j] for a, v in f["arms"][k].items()})
                            for cue, f in zip(("last", "first"), pair, strict=True)
                        },
                    }
                frame[k] = analysis
            frames[".".join((p.GROUPS[group_idx], *p.FRAMES[q][:2]))] = frame
            if group_idx == 0:
                bd = last
    count = prev.tally(frames)
    check(
        len(frames) == 12
        and count
        == 24 * (24 + 48 + 12) + 96 * (3 * 13 + 16 + 15 + 36) + 64 * 4
        <= p.FAMILY,
        "test family",
    )
    return {**meta, "count": count, "frames": frames}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
