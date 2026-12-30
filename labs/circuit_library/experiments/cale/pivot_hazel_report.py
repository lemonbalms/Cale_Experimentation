"""Paired, held-out tests of candidate channels and actual down-column edits."""

import json

from experiments.cale import pivot_grove_report as prev
from experiments.cale import pivot_hazel as p
from experiments.cale import pivot_hazel_data as d
from experiments.cale.causal_stats import check


def at(frame, key, j):
    return {k: v[j] for k, v in frame["arms"][key].items()}


def compare(frame, key, j, kind, label):
    z = at(frame, key, j)
    if kind == "keep":
        return z["value"], z[kind + label]
    return z[kind + label], z["15"]


def effect(frame, key, j, kind, label):
    a, b = compare(frame, key, j, kind, label)
    y = b["gap"] - a["gap"]
    if kind == "zero":
        native = at(frame, p.NATIVE, j)
        y = y - (native["15"]["gap"] - native[kind + label]["gap"])
    return y


def limits(frame, key, j, arm):
    base = frame["native"]["correct"][:, 1].sum()
    kept = at(frame, key, j)[arm]["C"][:, 1].sum()
    return int(kept), int(base)


def guard(checks, valid):
    return bool(valid and all(q["pass"] for q in checks.values()))


def channel(pair, bd, key, j, kind, n):
    last, first = pair
    name = "T" + str(n)
    tag = kind + name
    a, b = compare(last, key, j, kind, name)
    y = effect(last, key, j, kind, name)
    controls = {
        "matched": effect(last, key, j, kind, "M" + str(n)),
        "first": effect(first, key, j, kind, name),
    }
    validity = all(
        v["eligibility"]["eligible"] and v["controls"][key]["input"]["valid"]
        for v in pair
    )
    preserve = [limits(first, key, j, z) for z in ("15", tag)]
    if kind == "drop":
        for side in p.SUFFIXES[1:]:
            controls["up" + side] = effect(last, key + side, j, kind, name)
            controls["down" + side] = b["gap"] - at(last, key, j)[tag + side]["gap"]
        validity = validity and all(
            v["controls"][key]["remove"][tag]["group"]["matched"] for v in pair
        )
    if kind == "zero":
        preserve.extend(limits(v, p.NATIVE, j, tag) for v in pair)
    validity = validity and all(
        total > 0 and kept >= 0.95 * total for kept, total in preserve
    )
    checks = prev.Family()
    checks.test("positive", y[:, 1])
    for k, x in controls.items():
        checks.test(k, y[:, 1], x[:, 1])
    specific = guard(checks.tests, validity)
    other = prev.Family()
    other.both("asymmetry", y[:, 1], y[:, 0])
    other.both("correct", b["C"][:, 1], a["C"][:, 1])
    other.both("partner", a["T"][:, 1], b["T"][:, 1])
    if bd is not None:
        scope = effect(bd, key, j, kind, name)
        other.both("BD", y[:, 1], scope[:, 1])
        controls["BD"] = scope
    return {
        "delta": y.mean(0).tolist(),
        "raw": (b["gap"] - a["gap"]).mean(0).tolist(),
        "transitions": prev.transitions(a, b),
        "controls": {k: x.mean(0).tolist() for k, x in controls.items()},
        "preserve": preserve,
        "valid": bool(validity),
        "selective": specific,
        "tests": checks.tests,
        "extra": {"tests": other.tests},
    }


def factor(pair, key, j):
    last, first = pair
    z = at(last, key, j)

    def loss(k):
        return z["15"]["gap"] - z[k]["gap"]

    total = loss("both")
    v, g = loss("value"), loss("gate")
    drop = loss("dropT32")
    act, up = loss("act32"), loss("up32")
    t = prev.Family()
    metrics = {
        "value": v,
        "gate": g,
        "both": total,
        "value_over_gate": v - g,
        "value_at_original_gate": total - g,
        "gate_at_original_value": total - v,
        "interaction": v + g - total,
        "act": act,
        "up": up,
        "act_over_up": act - up,
        "product_interaction": act + up - drop,
        "act1": loss("act1"),
        "up1": loss("up1"),
        "act1_over_up1": loss("act1") - loss("up1"),
        "product1_interaction": loss("act1") + loss("up1") - loss("dropT1"),
        "scaled.plus": loss("dropT1") - loss("scaled.plus"),
        "scaled.minus": loss("dropT1") - loss("scaled.minus"),
    }
    for k, y in metrics.items():
        t.both(k, y[:, 1], 0)
    u = prev.Family()
    for k, x in (
        ("first", at(first, key, j)),
        *(("up" + side, at(last, key + side, j)) for side in p.SUFFIXES[1:]),
    ):
        u.test(k, v[:, 1], (x["15"]["gap"] - x["value"]["gap"])[:, 1])
    for side in p.SUFFIXES[1:]:
        u.test("down" + side, v[:, 1], loss("value" + side)[:, 1])
    valid = all(
        frame["eligibility"]["eligible"]
        and frame["controls"][key]["input"]["valid"]
        and frame["controls"][key]["remove"]["value"]["group"]["matched"]
        for frame in pair
    )
    for k in ("15", "value"):
        kept, base = limits(first, key, j, k)
        valid = valid and base > 0 and kept >= 0.95 * base
    passed = guard(u.tests, valid) and all(
        t.tests[k + ".more"]["pass"] for k in ("value", "value_over_gate")
    )
    return {
        "effects": {k: x.mean(0).tolist() for k, x in metrics.items()},
        "tests": t.tests,
        "selective": passed,
        "valid": bool(valid),
        "controls": {"tests": u.tests},
        "transitions": prev.transitions(z["value"], z["15"]),
    }


def choices(frame, key, j):
    return {
        k: {
            "gap": v["gap"].mean(0).tolist(),
            "C": v["C"].sum(0).tolist(),
            "T": v["T"].sum(0).tolist(),
        }
        for k, v in at(frame, key, j).items()
    }


def study(pair, bd, key, j):
    return {
        "vector": factor(pair, key, j),
        "channels": {
            kind + str(n): channel(pair, bd, key, j, kind, n)
            for n in p.SIZES
            for kind in ("drop", "keep", "zero")
        },
        "choices": {
            cue: choices(frame, key, j)
            for cue, frame in zip(("last", "first"), pair, strict=True)
        },
    }


def describe(frame):
    return {
        "baseline": frame["eligibility"],
        "native": frame["native"]["gap"].mean(0).tolist(),
        "controls": frame["controls"],
        "weights": {
            path: choices(frame, p.NATIVE, j) for j, path in enumerate(p.PATHS)
        },
    }


def main(root=p.ROOT):
    jobs, meta = d.load(root)
    frames = {}
    for i in range(1, 8, 2):
        bd = None
        for group in range(3):
            start = group * 8 + i
            pair = [d.align(jobs, k) for k in (start, start - 1)]
            name = ".".join((p.GROUPS[group], *p.FRAMES[i][:2]))
            frames[name] = {
                "last": describe(pair[0]),
                "first": describe(pair[1]),
                "results": {
                    key: {
                        path: study(pair, bd, key, j) for j, path in enumerate(p.PATHS)
                    }
                    for key in p.LEVELS
                },
            }
            if group == 0:
                bd = pair[0]
    count = prev.tally(frames)
    check(
        len(frames) == 12
        and count == 48 * (39 + 3 * (7 + 3 + 3 + 3 * 6)) + 32 * 9 * 2 <= p.FAMILY,
        "family coverage",
    )
    return {**meta, "count": count, "frames": frames}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
