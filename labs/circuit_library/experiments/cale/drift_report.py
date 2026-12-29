"""Verify the paired count intervention directly from the layer masks and four logits."""

import json
from itertools import product

import numpy as np

from experiments.cale import companions_report as old
from experiments.cale import drift_plan as p
from experiments.cale import lab_plan, preflight
from experiments.cale import spacing_data as d
from experiments.cale.causal_stats import check

PROBES = {
    prefix + stage
    for prefix in (
        "",
        "first.",
        "row.",
        "strict.",
        "a.zero.",
        "b.zero.",
        "a.row.",
        "b.row.",
        "a.strict.",
        "b.strict.",
    )
    for stage in p.STAGES
} | {s + "." + key for s, key in product(p.SIDES, ("first", "fixed.down", "fixed.out"))}
LOADS = ("gate", "up", "product", "down")
ALL = (1 << 40) - 1


def inspect(trace):
    check(set(trace) == PROBES | {"load." + k for k in LOADS}, "incomplete probes")
    for key in PROBES:
        n, rows, peak = trace[key]
        stage = key.split(".")[-1]
        limit = 95 if stage in ("out", "first") else 760
        width = 2048 if stage in ("down", "weighted", "out", "first") else 512
        check(
            type(n) is int
            and type(rows) is int
            and 0 <= rows <= limit
            and rows <= n <= rows * width
            and np.isfinite(peak)
            and peak >= 0
            and (n == 0) == (peak == 0),
            "impossible differences",
        )
    for key in LOADS:
        m, yes, no = trace["load." + key]
        check(
            m == trace["load.gate"][0]
            and 0 <= yes <= m <= 760
            and 0 <= no <= 760 - m
            and yes + no == trace[key][1]
            and all(int(q) == q for q in (m, yes, no)),
            "assignment mismatch",
        )


def validate(item, reference, x):
    check(set(item) == {"loads", "scores", "different", "trace"}, "item")
    inspect(item["trace"])
    loads = item["loads"]
    check(
        len(loads) == 40
        and all(type(k) is int and k % 2 == 0 and 0 <= k <= 10640 for k in loads),
        "loads",
    )
    z = item["scores"]
    flags = item["different"]
    check(set(z) == set(flags) == set(p.SIDES), "sides")
    for i, s in enumerate(p.SIDES):
        other = p.SIDES[1 - i]
        check(set(z[s]) == set(flags[s]) == set(p.MODES), "arms")
        check(
            z[s]["native"] == reference[x + p.TARGETS[i]][0] == z[s]["undo"],
            "native replay",
        )
        native = flags[s]["native"]
        check(
            native[0] == 0
            and native[1] == native[2]
            and native[1] & 1
            and native == flags[s]["undo"],
            "restored state",
        )
        check(
            not flags[s]["zero"][1] & 1 and not flags[s]["later"][0] & 1,
            "first-layer control",
        )
        for mode in p.MODES:
            a, b, same = flags[s][mode]
            row = z[s][mode]
            check(len(row) == 4 and np.isfinite(row).all(), "four scores")
            check(same == flags[other][mode][2], "asymmetric flag")
            for mask, other_z in zip(
                (a, b, same),
                (z[s]["native"], z[other]["native"], z[other][mode]),
                strict=True,
            ):
                check(type(mask) is int and 0 <= mask <= ALL, "layer mask")
                if not (mask >> 39):
                    check(row == other_z, "same final state but different score")
            check(
                (a | b) == (a | native[1]) == (b | native[1]), "inconsistent equality"
            )


def panel(root, seed):
    source, _, hashes = old.half(root, seed)
    rows = [None] * 48
    signatures = []
    for job in range(3):
        folder = root / p.parent.p.SEEDS[seed]
        parent = preflight.read(folder / f"companions-{job}.json")
        data = preflight.read(folder / f"drift-{job}.json")
        spec = p.contract(parent)
        check(
            lab_plan.digest(parent) == hashes[job]
            and {k: v for k, v in data.items() if k != "results"} == spec,
            "reference changed",
        )
        for block, result in zip(spec["blocks"], data["results"], strict=True):
            check(set(result) == set(p.TARGETS) and rows[block] is None, "row")
            for x in p.TARGETS:
                validate(result[x], source[block], x)
            rows[block] = (source[block], result)
        signatures.append(lab_plan.digest(data))
    check(all(rows), "missing lists")
    return rows, signatures


def arithmetic(traces):
    info = {}
    for k in sorted(PROBES):
        v = np.array([t[k] for t in traces])
        info[k] = [
            int((v[:, 0] > 0).sum()),
            int(v[:, 0].sum()),
            int(v[:, 1].sum()),
            float(v[:, 2].max()),
        ]
    info["loads"] = {
        k: np.asarray([t["load." + k] for t in traces], dtype=int).sum(0).tolist()
        for k in LOADS
    }
    info["initial"] = sum(bool(t["gate"][0] or t["up"][0]) for t in traces)
    return info


def winners(z):
    return z == z.max(axis=-1, keepdims=True)


def changes(a, b):
    return (winners(a) != winners(b)).any(-1)


def margins(z):
    return z[..., 3] - z[..., :3].max(axis=-1)


def compare(a, b):
    change = changes(a, b)
    dv = margins(b) - margins(a)
    return {
        "score_changes": int((a != b).any(-1).sum()),
        "winner_set_changes": int(change.sum()),
        "unique_to_unique_changes": int(
            (change & (winners(a).sum(-1) == 1) & (winners(b).sum(-1) == 1)).sum()
        ),
        "D_margin_change": float(dv.mean()),
        "absolute_D_margin_change": float(np.abs(dv).mean()),
    }


def grade(rows, x, terms):
    check(len(rows) == 96, "need both halves for a cohort verdict")
    items = [r[x] for _, r in rows]
    info = arithmetic([q["trace"] for q in items])
    z = {
        m: np.array([[q["scores"][s][m] for s in p.SIDES] for q in items])
        for m in p.MODES
    }
    solo = np.asarray([prev["solo" + x][0] for prev, _ in rows])
    native = z["native"]
    opposite = native[:, ::-1]
    maps = {
        "peer": (native[:, 0], native[:, 1]),
        "zero": (native, z["zero"]),
        "zero_to_opposite": (opposite, z["zero"]),
        "later": (native, z["later"]),
        "fixed_zero": (z["later"], z["all"]),
        "all": (opposite, z["all"]),
        "back": (native, z["back"]),
        "undo": (native, z["undo"]),
        "alone": (z["alone"][:, 0], z["alone"][:, 1]),
        "solo": (solo, z["alone"][:, 0]),
    }
    for mode in ("zero", "fixed_zero", "later"):
        terms[x + "." + mode] = changes(*maps[mode]).mean(axis=1)
    stats = {name: compare(a, b) for name, (a, b) in maps.items()}
    controls = {}
    for key, pos in (
        ("zero", 1),
        ("all", 1),
        ("back", 0),
        ("undo", 0),
        ("alone", 2),
        ("later", 0),
    ):
        masks = [q["different"][s][key][pos] for q in items for s in p.SIDES]
        controls[key] = {
            "exact_all_layers": masks.count(0),
            "differences_by_layer": [
                sum((v >> i) & 1 for v in masks) for i in range(40)
            ],
        }
    perf = {
        s: {
            m: {
                "D": int((margins(v[:, i]) > 0).sum()),
                "B": int(((v[:, i, 1:2] > v[:, i, [0, 2, 3]]).all(-1)).sum()),
                "ties": int((winners(v[:, i]).sum(-1) > 1).sum()),
                "mean_D_margin": float(margins(v[:, i]).mean()),
            }
            for m, v in z.items()
        }
        for i, s in enumerate(p.SIDES)
    }
    strict = {
        "projection": info["initial"] == 96
        and all(
            info[k][0] == 0
            for k in PROBES
            if k.startswith(("a.zero.", "b.zero.", "row."))
        ),
        "load_association": all(info["loads"][k][2] == 0 for k in ("gate", "up")),
        "zero_sufficient": stats["zero_to_opposite"]["score_changes"] == 0,
        "counts": all(
            controls[k]["exact_all_layers"] == 192 and stats[k]["score_changes"] == 0
            for k in ("all", "back")
        ),
        "isolation": controls["alone"]["exact_all_layers"] == 192
        and stats["alone"]["score_changes"] == 0,
    }
    return {
        "trace": info,
        "comparisons": stats,
        "hidden": controls,
        "performance": perf,
        "strict": strict,
    }, z


def summarize(rows):
    terms = {}
    items = {}
    paired = {}
    for x in p.TARGETS:
        items[x], paired[x] = grade(rows, x, terms)
    for mode in ("native", "alone"):
        for i, s in enumerate(p.SIDES):
            a, b = (margins(paired[x][mode][:, i]) for x in p.TARGETS)
            terms[f"{mode}.{s}.D"] = (a > 0).astype(float) - (b > 0)
            terms[f"{mode}.{s}.margin"] = a - b
    return {"targets": items, "tests": d.tests(terms)}


def report(root=p.parent.p.ROOT):
    sections = {}
    for label, seeds in p.parent.p.COHORTS.items():
        (a, ha), (b, hb) = [panel(root, seed) for seed in seeds]
        sections[label] = summarize(a + b) | {"files": ha + hb}
    return {"protocol": lab_plan.digest(p.RULES), "studies": sections}


if __name__ == "__main__":
    print(json.dumps(report(), allow_nan=False, indent=2))
