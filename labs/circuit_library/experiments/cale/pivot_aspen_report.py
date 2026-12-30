"""Partition the channel-to-decoder change without selecting rows by performance."""

import json
from math import factorial

import numpy as np

from experiments.cale import pivot_aspen as p
from experiments.cale import pivot_aspen_data as d
from experiments.cale.causal_stats import check
from experiments.cale.pivot_grove_report import Family, tally
from experiments.cale.pivot_maple_report import allocation

METRICS = ("suppressA", "raiseC", "gap")
READS = {
    "natural": ("drop", "base"),
    "direct": ("drop", "direct"),
    "fixed": ("pos", "neg"),
    "fixed_direct": ("pos", "fixed"),
}


def oriented(x):
    return np.stack((-x[..., 0], x[..., 2], x[..., 2] - x[..., 0]), axis=-1)


def centered(x):
    # Leave centered differences integer-scaled for exact sign comparisons.
    check(x.shape[-1] == 30, "all letters")
    center = x[..., 4:26].sum(-1)
    return np.stack((center - 22 * x[..., 0], 22 * x[..., 2] - center), axis=-1)


def mean(v):
    return v.mean(0).tolist()


def run_tests(s, key, v):
    check(v.shape == (96, 2), "paired shape")
    for j in range(2):
        s.both(f"{key}.{j}", v[:, j], 0)


def passed(s, key, j):
    return s.tests[f"{key}.{j}.more"]["pass"]


def brief(f, z):
    pred = d.win(z)
    ok = f["ok"]
    true = f["truth"]
    alt = f["ends"][:, ::-1]
    return {
        "letters": mean(z[..., :4]),
        "C": (ok & (pred == true)).sum(0).tolist(),
        "T": (ok & (pred == alt)).sum(0).tolist(),
        "chosen": [(pred == j).sum(0).tolist() for j in range(32, 36)],
        "ties": (pred < 0).sum(0).tolist(),
    }


def delta(f, k, kind):
    a = f["scores"][k]
    if kind == "fixed":
        return a["neg"] - a["pos"]
    if kind == "orth":
        return a["orth.neg"] - a["orth.pos"]
    return a["base"] - a["drop"]


def compare(pair, k, kind):
    a, b = pair
    effect = delta(a, k, kind)
    v = oriented(effect)
    c = centered(effect)
    control = oriented(delta(b, k, kind))
    s = Family()
    refs = {}
    if kind == "fixed" and k in (p.NATIVE, "core"):
        refs["orth"] = oriented(delta(a, k, "orth"))
    if kind == "natural" and k == "core":
        for side in ("plus", "minus"):
            refs[side] = oriented(delta(a, k + "." + side, "natural"))
    guard = all(f["eligibility"]["eligible"] for f in pair)
    if refs:
        guard = guard and all(
            (
                f["column"][k]["valid"]
                if kind == "fixed"
                else f["input"]["group"]["matched"]
            )
            for f in pair
        )
    for j, name in enumerate(METRICS):
        run_tests(s, name, v[..., j])
        run_tests(s, name + ".first", v[..., j] - control[..., j])
        if j < 2:
            run_tests(s, name + ".center", c[..., j])
        for label, w in refs.items():
            run_tests(s, name + "." + label, v[..., j] - abs(w[..., j]))
    run_tests(s, "dominance", v[..., 0] - v[..., 1])

    def accept(name, j):
        keys = [name, *(name + "." + label for label in refs)]
        if name != "gap":
            keys.append(name + ".center")
        return bool(guard and all(passed(s, q, j) for q in keys))

    return {
        "letters": mean(effect[..., :26]),
        "oriented": mean(v),
        "centered": mean(c / 22),
        "first": mean(control),
        "controls": {q: mean(x) for q, x in refs.items()},
        "valid": bool(guard),
        "qualified": {name: [accept(name, j) for j in range(2)] for name in METRICS},
        "tests": s.tests,
    }


def paths(pair, scenario, key):
    a = pair[0]
    bits = {k: w for k, w in p.DIRECT.items() if key == "parts" or w < 16}
    x, y = [f["paths"][scenario][key] for f in pair]

    def alloc(z):
        return allocation(np.moveaxis(oriented(z), -2, -1), bits)

    table = alloc(x)
    baseline = alloc(y)
    denom = factorial(len(bits))
    s = Family()
    effects = {}
    for name, z in table.items():
        for i, field in enumerate(METRICS):
            run_tests(s, name + "." + field, z[..., i])
            run_tests(
                s, name + "." + field + ".first", z[..., i] - baseline[name][..., i]
            )
        effects[name] = {
            "value": mean(z / denom),
            "first": mean(baseline[name] / denom),
            "alone": mean(oriented(x[:, :, bits[name]] - x[:, :, 0])),
            "last": mean(oriented(x[:, :, -1] - x[:, :, -1 - bits[name]])),
        }
    for i in range(4):
        for j in range(i):
            run_tests(s, f"s{i}-s{j}", table[f"s{i}"][..., 2] - table[f"s{j}"][..., 2])
    wins = d.win(x)
    valid = a["ok"]
    from_alt = valid & (wins[:, :, 0] == a["ends"][:, ::-1])
    return {
        "effects": effects,
        "net": mean(oriented(x[:, :, -1] - x[:, :, 0])),
        "from_alt": from_alt.sum(0).tolist(),
        "restored": (from_alt[:, :, None] & (wins == a["truth"][:, :, None]))
        .sum(0)
        .tolist(),
        "correct": (valid[:, :, None] & (wins == a["truth"][:, :, None]))
        .sum(0)
        .tolist(),
        "tests": s.tests,
    }


def readers(pair, matched):
    a, _ = pair
    r = a["readout"]
    drift = {}
    for name in p.EDITS:
        retained = []
        for q in pair:
            y = d.win(q["readout"]["native"][name])
            retained.append((q["ok"] & (y == q["truth"])).sum(0).tolist())
        drift[name] = {
            "correct": retained,
            "delta": mean(oriented(r["native"][name] - r["native"]["untouched"])),
        }
    keep = [
        all(
            z[i] >= 0.95 * q["ok"][:, i].sum()
            for item in drift.values()
            for q, z in zip(pair, item["correct"], strict=True)
        )
        for i in range(2)
    ]
    s = Family()
    output = {}
    for label, (l, h) in READS.items():
        values = {k: oriented(r[h][k] - r[l][k]) for k in ("untouched", *p.EDITS)}
        diff = {k: values["untouched"] - values[k] for k in p.EDITS}
        check(
            np.array_equal(diff["joint"], diff["A"] + diff["C"]), "separate row effects"
        )
        passed_rows = {}
        for i, field in enumerate(METRICS):
            prefix = label + "." + field
            effect = diff["joint"][..., i]
            run_tests(s, prefix, effect)
            for null in ("plus", "minus"):
                run_tests(s, prefix + "." + null, effect - abs(diff[null][..., i]))
            passed_rows[field] = [
                bool(
                    matched
                    and keep[j]
                    and all(q["eligibility"]["eligible"] for q in pair)
                    and all(passed(s, prefix + t, j) for t in ("", ".plus", ".minus"))
                )
                for j in range(2)
            ]
        output[label] = {
            "values": {k: mean(q) for k, q in values.items()},
            "attenuation": {k: mean(q) for k, q in diff.items()},
            "qualified": passed_rows,
        }
    return {
        "native": drift,
        "keep": keep,
        "effects": output,
        "choices": {k: {q: brief(a, x) for q, x in v.items()} for k, v in r.items()},
        "tests": s.tests,
    }


def frame(pair, matched):
    a, _ = pair
    movements = {}
    for k in a["scores"]:
        if k.endswith((".plus", ".minus")):
            continue
        arms = a["scores"][k]
        t = {
            "product": mean(a["values"][k]),
            "arms": {q: brief(a, v) for q, v in arms.items()},
            "fixed": compare(pair, k, "fixed"),
        }
        if k != p.NATIVE:
            t["natural"] = compare(pair, k, "natural")
            peer = (
                a["ends"][:, ::-1]
                if k in p.LEVELS
                else a["ends"] ^ (1 if k == "parallel" else 3)
            )
            risk = a["ok"] & (d.win(arms["drop"]) == peer)
            t["risk"] = risk.sum(0).tolist()
            t["recovery"] = (risk & (d.win(arms["base"]) == a["truth"])).sum(0).tolist()
        movements[k] = t
    return {
        "eligibility": [q["eligibility"] for q in pair],
        "controls": [{"residual": q["input"], "column": q["column"]} for q in pair],
        "movements": movements,
        "transmission": {
            scenario: {k: paths(pair, scenario, k) for k in ("full", "parts")}
            for scenario in p.SCENARIOS
        },
        "decoder": readers(pair, matched),
    }


def main(root=p.ROOT):
    jobs, meta = d.load(root)
    frames = {}
    for i in range(1, 24, 2):
        pair = [d.align(jobs, j) for j in (i, i - 1)]
        key = ".".join((p.GROUPS[i // 8], *p.FRAMES[i % 8][:2]))
        frames[key] = frame(pair, meta["geometry"]["matched"])
    count = tally(frames)
    check(
        len(frames) == 12
        and count == 12 * (480 + 96 + 144 + 5 * 36 + 48) + 8 * 4 * 36 <= p.FAMILY,
        "test count",
    )
    return {**meta, "count": count, "frames": frames}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
