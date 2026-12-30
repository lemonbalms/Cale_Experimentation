"""Paired estimands on signed values, independently switched messages and margins."""

import json
from math import factorial

import numpy as np

from experiments.cale import pivot_grove_report as prev
from experiments.cale import pivot_maple as p
from experiments.cale import pivot_maple_data as d
from experiments.cale.causal_stats import check
from experiments.cale.pivot_willow_report import describe, mean, preserved


def summary(x):
    return {
        "C": x["C"].sum(0).tolist(),
        "T": x["T"].sum(0).tolist(),
        "gap": mean(x["gap"]),
        "lead": mean(x["lead"]),
    }


def at(grid, j):
    return {n: v[:, :, j] for n, v in grid.items()}


def both(family, k, x):
    return family.both(k, x, np.zeros_like(x))


def fixed(pair, k):
    last, first = pair
    a = last["arms"][k]
    f = first["arms"][k]
    tests = prev.Family()

    def change(x, tag, l, r):
        z = x[tag + "." + l]["gap"] - x[tag + "." + r]["gap"]
        return z * np.array([-1, 1])  # Y-X for both endings

    comparisons = {
        "three": ("3.neg", "3.pos"),
        "ten": ("10.neg", "10.pos"),
        "negative": ("10.neg", "3.neg"),
        "positive": ("3.pos", "10.pos"),
    }
    contrasts = {}
    for name, (l, r) in comparisons.items():
        v = change(a, "real", l, r)
        u = change(a, "orth", l, r)
        control = change(f, "real", l, r)
        positive = both(tests, name, v[:, 1])
        null = tests.test(name + ".orth", v[:, 1], abs(u[:, 1]))
        both(tests, name + ".first", v[:, 1] - control[:, 1])
        both(tests, name + ".label", v[:, 1] - v[:, 0])
        contrasts[name] = {
            "YminusX": mean(v),
            "orth": mean(u),
            "first": mean(control),
            "directional": bool(positive and null),
        }
    for j in range(2):
        both(tests, "invert." + str(j), (a["invert"]["gap"] - a["base"]["gap"])[:, j])
    ok = all(
        q["eligibility"]["eligible"]
        and all(z["valid"] for z in q["rotations"][k].values())
        for q in pair
    )
    if k != p.NATIVE:
        ok = ok and all(q["controls"][k]["valid"] for q in pair)
    keep = preserved(first, [f[n] for n in ("base", "invert", "zero", *p.FIXED)])
    x = last["values"][k]
    return {
        "mean": mean(x),
        "positive": (x > 0).sum(0).tolist(),
        "negative": (x < 0).sum(0).tolist(),
        "last": describe(a),
        "first": describe(f),
        "rotation": [z["rotations"][k] for z in pair],
        "inversion": prev.transitions(a["base"], a["invert"]),
        "valid": bool(ok and keep),
        "retained": keep,
        "effects": contrasts,
        "verdict": {
            n: bool(v["directional"] and ok and keep) for n, v in contrasts.items()
        },
        "tests": tests.tests,
    }


def factors(pair, k):
    last, first = pair

    def gain(frame, key):
        a = frame["arms"][key]
        return a["base"]["gap"] - a["drop"]["gap"]

    a = last["arms"][k]
    z, s, m, b = [a[n]["gap"] for n in ("drop", "sign", "size", "base")]
    sign = (s - z + b - m) / 2
    size = (m - z + b - s) / 2
    check(np.array_equal(sign + size, b - z), "two-factor sum")
    values = {
        "total": b - z,
        "sign": sign,
        "size": size,
        "difference": sign - size,
        "interaction": b - m - s + z,
        "sign_at_start": s - z,
        "sign_at_end": b - m,
        "size_at_start": m - z,
        "size_at_end": b - s,
    }
    tests = prev.Family()
    for name, v in values.items():
        both(tests, name, v[:, 1])
    for tag, x in (
        ("first", gain(first, k)),
        ("plus", gain(last, k + ".plus")),
        ("minus", gain(last, k + ".minus")),
    ):
        both(tests, tag, (b - z - x)[:, 1])
    both(tests, "returns", a["base"]["C"][:, 1].astype(int) - a["drop"]["C"][:, 1])
    both(tests, "flips", a["drop"]["T"][:, 1].astype(int) - a["base"]["T"][:, 1])
    aa, bb = (last["values"][q] for q in (p.NATIVE, k))
    flipped = (aa * bb < 0) & last["native"]["correct"]
    return {
        "effects": {n: mean(v) for n, v in values.items()},
        "restoration": prev.transitions(a["drop"], a["base"]),
        "sign_changes": flipped.sum(0).tolist(),
        "within": {name: (x["C"] & flipped).sum(0).tolist() for name, x in a.items()},
        "tests": tests.tests,
    }


def allocation(x, bits):
    """Integer-scaled Shapley partition. Keep dyadic contrasts exact for signs."""
    n = len(bits)
    check(x.shape[-1] == 2**n, "all orders")
    out = {}
    for name, b in bits.items():
        total = 0
        for i in range(2**n):
            if i & b:
                continue
            j = i.bit_count()
            total = total + factorial(j) * factorial(n - j - 1) * (
                x[..., i | b] - x[..., i]
            )
        out[name] = total
    check(
        np.array_equal(sum(out.values()), factorial(n) * (x[..., -1] - x[..., 0])),
        "all orders sum",
    )
    return out


def analyze(x, first, bits):
    stat = prev.Family()
    terms = allocation(x, bits)
    control = allocation(first, bits)
    n = len(bits)
    y = {}
    for name, bit in bits.items():
        change = terms[name]
        low = x[..., bit] - x[..., 0]
        high = x[..., -1] - x[..., -1 - bit]
        both(stat, name, change[:, 1])
        both(stat, name + ".first", (change - control[name])[:, 1])
        for tag, value in (("alone", low), ("last", high), ("difference", high - low)):
            both(stat, name + "." + tag, value[:, 1])
        y[name] = {
            "value": mean(change / factorial(n)),
            "first": mean(control[name] / factorial(n)),
            "alone": mean(low),
            "last": mean(high),
        }
    return {"effects": y, "net": mean(x[..., -1] - x[..., 0]), "tests": stat.tests}


def paths(pair, k):
    last, first = pair

    def extract(v, kind):
        x = v["split"][k]
        if kind == "messages":
            return v["messages"][k]["gap"]
        if kind == "loss":
            return x["base"]["gap"] - x["drop"]["gap"]
        return x[kind]["gap"]

    result = {}
    for name in ("base", "drop", "loss", "messages"):
        result[name] = analyze(
            extract(last, name),
            extract(first, name),
            p.MESSAGES if name == "messages" else p.SPLIT,
        )
    result["split"] = {q: summary(last["split"][k][q]) for q in p.REFERENCES}
    m = last["messages"][k]
    result["grid"] = summary(m)
    result["returns"] = [prev.transitions(at(m, 0), at(m, j)) for j in range(32)]
    return result


def margin_set(a, b, selected, target=None):
    # Each argument is (intact, drop), first held then live.
    y = np.stack([z["gap"][:, 1] for z, _ in (a, b)], axis=1)
    x = np.stack([z["gap"][:, 1] for _, z in (a, b)], axis=1)
    lost = np.stack([z["C"][:, 1] & w["T"][:, 1] for z, w in (a, b)], axis=1)
    support = selected & (abs(y[:, 0] - y[:, 1]) <= 0.25)
    if target is not None:
        support &= (abs(y - target) <= 0.25).all(1)

    def describe_set(mask):
        count = int(mask.sum())

        def avg(v):
            return mean(v[mask]) if count else None

        def counts(item):
            return [int(v[item]["C"][:, 1][mask].sum()) for v in (a, b)]

        return {
            "n": count,
            "before": avg(y),
            "after": avg(x),
            "loss": avg(y - x),
            "correct_before": counts(0),
            "correct_after": counts(1),
            "rival_after": [int(v["T"][:, 1][mask].sum()) for _, v in (a, b)],
            "lost": lost[mask].sum(0).tolist(),
        }

    return (
        {
            "all": describe_set(selected),
            "supported": describe_set(support),
            "enough": bool(selected.any() and support.sum() >= 0.90 * selected.sum()),
        },
        (y - x)[:, 1] - (y - x)[:, 0],
        lost[:, 1].astype(int) - lost[:, 0].astype(int),
    )


def margin(frame, k):
    mask = frame["native"]["correct"][:, 1]
    a = frame["split"][k]
    raw, loss, lost = margin_set(
        *[tuple(at(a[v], j) for v in p.REFERENCES) for j in (0, 15)], mask
    )
    tests = prev.Family()
    for name, v in (("loss", loss), ("flips", lost)):
        both(tests, "raw." + name, v)
    result = {"raw": raw}
    for target, paths in frame["margins"][k].items():
        t = {"geometry": {k: v["geometry"] for k, v in paths.items()}}

        def get(kind, paths=paths, target=target):
            return margin_set(
                *[tuple(at(paths[path][kind], j) for j in (0, 1)) for path in d.PATHS],
                mask,
                target=float(target),
            )

        t["match"], x, y = get("match")
        t["valid"] = bool(
            t["match"]["enough"] and all(g["matched"] for g in t["geometry"].values())
        )
        for name, v, u in (("loss", x, loss), ("flips", y, lost)):
            both(tests, target + "." + name, v)
            both(tests, target + "." + name + ".raw", v - u)
        for q in ("plus", "minus"):
            t[q], h, z = get(q)
            both(tests, target + ".loss." + q, x - h)
            both(tests, target + ".flips." + q, y - z)
        result[target] = t
    result["tests"] = tests.tests
    return result


def main(root=p.ROOT):
    jobs, meta = d.load(root)
    frames = {}
    for i in range(1, 24, 2):
        pair = [d.align(jobs, q) for q in (i, i - 1)]
        last = pair[0]
        name = ".".join((p.GROUPS[i // 8], *p.FRAMES[i % 8][:2]))
        frames[name] = {
            "eligible": [v["eligibility"] for v in pair],
            "controls": [v["controls"] for v in pair],
            "original": [v["native"]["correct"].sum(0).tolist() for v in pair],
            "fixed": {k: fixed(pair, k) for k in p.CONTEXTS},
            "swap": {
                k: {
                    "factors": factors(pair, k),
                    "paths": paths(pair, k),
                    "margin": margin(last, k),
                }
                for k in p.LEVELS
            },
        }
    count = prev.tally(frames)
    check(
        len(frames) == 12 and count == 12 * (3 * 32 + 2 * (28 + 170 + 36)) <= p.FAMILY,
        "test family",
    )
    return {**meta, "count": count, "frames": frames}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
