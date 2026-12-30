"""Recompute the factorial effects of the actual downstream writes in each cohort."""

import json
import re

import numpy as np

from experiments.cale import pivot_carry as p
from experiments.cale import pivot_quartet_report as q
from experiments.cale import trio_stats
from experiments.cale.causal_stats import check

DIRECTIONS = (
    "moe.alone",
    "moe.after",
    "attention.alone",
    "attention.after",
    "interaction",
    "adaptive",
)
ARMS = (*p.ARMS, "natural")


def read(root, name):
    rows, hashes, weights, fit, sentinel = q.base.read(
        root, study=p.Study(name), key="carry", width=2
    )
    prev = p.preflight.read(p.ROOT / "pivot-quartet.json")
    cache = {}
    ref = q.base.raw.read(p.ROOT / "pivot-346/quartet-0.json", cache)
    check(
        cache.items() <= prev["hashes"]["last"].items()
        and ref["weights"] == weights
        and ref["fit"] == fit
        and ref["natural"][:4] == sentinel,
        "sentinel mismatch",
    )
    for row in rows:
        e = row["endpoints"]
        check(
            len(e) == 7
            and all(re.fullmatch("[0-9a-f]{64}", v) for v in e)
            and e[0] == e[5] == e[6]
            and e[1] == e[4]
            and len(set(e)) == 4,
            "projection check",
        )
        for values in row["scores"].values():
            check(
                values[:4] == values[56:60] == values[60:64]
                and values[4:8] == values[52:56],
                "broken clamp or repair",
            )
    return rows, hashes


def geometry(rows):
    m = np.array([[r[1] for r in row["reads"]] for row in rows])
    check(
        m.shape == (96, 6, 16, 2, 2, 3)
        and np.isfinite(m).all()
        and not m[..., [0, 2]].any()
        and (m[..., 1] > 0).all(),
        "filter",
    )
    moved = np.array([r["seed"] for r in rows])
    check(
        moved.shape == (96, 3, 4) and np.isfinite(moved).all() and (moved >= 0).all(),
        "seed",
    )
    blocks = []
    for row in rows:
        check(
            [v[0] for v in row["clamp"]] == list(range(34, 40))
            and row["clamp"][0][1] is None,
            "clamp location",
        )
        blocks.append(
            [e for i, a, b in row["clamp"] for e in ([b] if i == 34 else [a, b])]
        )
    d = np.array(blocks)
    check(
        d.shape == (96, 11, 2, 2)
        and np.isfinite(d).all()
        and (d >= 0).all()
        and (d[:, :, 1] >= d[:, :, 0]).all(),
        "clamp norms",
    )
    return {
        "missing": int((moved <= 0).sum()),
        "seed_mean": float(moved.mean()),
        "min_held": d[:, :, 0].min(0).tolist(),
        "max_held": d[:, :, 1].max(0).tolist(),
        "empty_proposals": int((d[:, :, 0] == 0).sum()),
    }


def effects(a):
    full, carry, moe, attention = [a[k] for k in p.PATHS]
    increments = {
        "moe.alone": moe - carry,
        "moe.after": full - attention,
        "attention.alone": attention - carry,
        "attention.after": full - moe,
        "interaction": full - moe - attention + carry,
        "adaptive": full - carry,
    }
    check(tuple(increments) == DIRECTIONS, "path order")
    return {
        **a,
        "majority": 2 * carry - full,
        **{
            k + suffix: sign * v
            for k, v in increments.items()
            for sign, suffix in ((1, ".up"), (-1, ".down"))
        },
    }


def terms(data):
    tests, positions = {}, {}
    for k, metric in (("scores", "margin"), ("wins", "wins")):
        parts = {}
        positions[metric] = {}
        for name, x in data.items():
            vals = {
                label: q.identity(x[k], 1 + 3 * i) for i, label in enumerate(p.PATHS)
            }
            positions[metric][name] = {
                label: (a.mean(0) / 6).tolist() for label, a in vals.items()
            }
            parts[name] = effects(
                {
                    label: a.sum(1) / (24 if metric == "margin" else 1)
                    for label, a in vals.items()
                }
            )
        for label, main in parts["target"].items():
            tests[label + "." + metric] = (main, 0)
            tests[label + ".adjusted." + metric] = (main - parts["control"][label], 0)
    check(len(tests) == 68 and 2 * len(tests) <= p.FAMILY, "multiplicity")
    return tests, positions


def verdict(ok, tests):
    out = {"valid": ok}
    for metric in ("margin", "wins"):

        def passed(k, metric=metric):
            return (
                ok
                and tests[k + "." + metric]["pass"]
                and tests[k + ".adjusted." + metric]["pass"]
            )

        valid = passed("full")
        for k in p.PATHS:
            out[k + "." + metric] = valid and passed(k)
        out["majority." + metric] = valid and passed("carry") and passed("majority")
        for k in DIRECTIONS:
            for direction in (".up", ".down"):
                out[k + direction + "." + metric] = valid and passed(k + direction)
    return out


def grade(words, inputs):
    data = {}
    audit = {}
    for name, rows in inputs.items():
        x = q.decode(words, rows, "last")
        data[name] = x
        gate = {}
        for key, i in (("clean", 0), ("natural", 16)):
            gate[key] = [
                q.gates.grade_pair(
                    {
                        "native": x["won"][:, i, None, j : j + 2],
                        "gap": x["gap"][:, i, None, j : j + 2],
                    },
                    0,
                )
                for j in (0, 2)
            ]
        audit[name] = {
            "gate": gate,
            "geometry": geometry(rows),
            "scores": {
                key: {
                    "correct": int(x["won"][:, i].sum()),
                    "ties": int(x["ties"][:, i].sum()),
                    "gap": float(x["gap"][:, i].mean()),
                    "rival_wins": int(x["wins"][:, i, :, 1:].sum()),
                }
                for i, key in enumerate(ARMS)
            },
        }
    ok = all(
        not m["geometry"]["missing"]
        and all(g["pass"] for layout in m["gate"].values() for g in layout)
        for m in audit.values()
    )
    t, slots = terms(data)
    tests = trio_stats.evaluate(t, family=p.FAMILY)
    return {
        "audit": audit,
        "by_receiver": slots,
        "tests": tests,
        "verdict": verdict(ok, tests),
    }


def main(root=p.ROOT):
    raw = {k: read(root, k) for k in p.GROUPS}
    mismatch = {}
    for label, j in (("natural", 16), ("clean", 0)):
        mismatch[label] = [
            i
            for i, (a, b) in enumerate(
                zip(raw["target"][0], raw["control"][0], strict=True)
            )
            if any(
                a["scores"][k][4 * j : 4 * j + 4] != b["scores"][k][4 * j : 4 * j + 4]
                for k in q.base.KEYS
            )
        ]
    check(
        not mismatch["natural"]
        and all(
            a["endpoints"][0] == b["endpoints"][0]
            for a, b in zip(raw["target"][0], raw["control"][0], strict=True)
        ),
        "changed original",
    )
    cohorts = {
        tag: grade(words, {name: r[0][i * 96 : i * 96 + 96] for name, r in raw.items()})
        for i, (tag, words) in enumerate(zip(("A", "B"), p.groups(), strict=True))
    }
    return {
        "plan": p.frozen()["plan"],
        "family": p.FAMILY,
        "hashes": {k: r[1] for k, r in raw.items()},
        "mismatch": mismatch,
        "cohorts": cohorts,
        "win_denominator": 24,
        "repeated": {
            k: all(c["verdict"][k] for c in cohorts.values())
            for k in cohorts["A"]["verdict"]
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
