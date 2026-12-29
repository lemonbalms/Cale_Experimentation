"""Independent raw-score reconstruction and paired bootstrap for the L19 location study."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.cale import addition_audit as a
from experiments.cale import causal_regions as p
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check
from experiments.cale.suffix_audit import experiment

CURRENT = ("regions", "recheck")


def include(seen, rows):
    group = {tuple(sorted(r["list"])) for r in rows}
    check(len(group) == 48 and not group & seen, "list overlap")
    seen.update(group)
    return lab_plan.digest(sorted(group))


def history():
    seen = a.history()
    for name in a.CURRENT:
        include(seen, experiment(name).rows())
    check(len(seen) == 4032, "history")
    return seen


@lru_cache(maxsize=1)
def weights():
    rng = np.random.default_rng(291953)
    counts = np.zeros((100000, 48), dtype=np.uint8)
    for first in (0, 24):
        ids = rng.integers(0, 24, size=(100000, 24)) + first
        np.add.at(counts, (np.arange(100000)[:, None], ids), 1)
    check(
        (counts[:, :24].sum(1) == 24).all() and (counts[:, 24:].sum(1) == 24).all(),
        "strata",
    )
    return counts.astype(float)


def verify_bounds(entries, multiplicity=30):
    # Independent order statistics with linear interpolation instead of np.quantile.
    for start in range(0, len(entries), 16):
        group = entries[start : start + 16]
        x = np.array([v for _, v in group], dtype=float)
        samples = (x @ weights().T) / 48
        positions = [
            99999 * q for q in (0.025 / multiplicity, 1 - 0.025 / multiplicity)
        ]
        samples.partition([n for q in positions for n in (int(q), int(q) + 1)], axis=1)
        for column, q in zip((0, 2), positions, strict=True):
            i = int(q)
            bound = samples[:, i] + (samples[:, i + 1] - samples[:, i]) * (q - i)
            check(
                np.allclose(
                    bound, [r["ci"][column] for r, _ in group], rtol=0, atol=1e-10
                ),
                "interval",
            )


def reconstruct(values, key):
    if key in p.FORWARD:
        return values[key] - values["base"], [
            values[key + "_" + r] - values["base"] for r in p.ROT
        ]
    if key in p.BACK:
        return values["all"] - values[key], [
            values["all"] - values[key + "_" + r] for r in p.ROT
        ]
    check(key in ("super", "sub"), "unknown contrast")
    interaction = values["all"] + values["base"] - values["list"] - values["options"]
    ctrls = [
        values["all"]
        + values["base"]
        - values["undo_" + k + "_" + r]
        - values[k + "_" + r]
        for k in ("list", "options")
        for r in p.ROT
    ]
    return interaction if key == "super" else -interaction, ctrls


def metrics(data, rec, j, handler, *, multiplicity=30, unsigned=()):
    entries = []

    def record(entry, vals):
        entries.append((entry, vals))
        return a.verify_entry(entry, vals)

    native = True
    for e in range(2):
        a0 = data[j, e, 0, "base"]
        a1 = data[j, e, 1, "base"]
        native &= record(rec["native"][e], [a1[i] - a0[i] for i in range(48)])
    passed = {}
    for k, c in rec["contrasts"].items():
        ok = native
        for e in range(2):
            for s in range(2):
                columns = c["cells"][e][s]
                vals = [[] for _ in columns]
                for i in range(48):
                    obs, ctrls = handler(
                        {
                            key: tab[i]
                            for (f, end, t, key), tab in data.items()
                            if (f, end, t) == (j, e, s)
                        },
                        k,
                    )
                    signed = obs if s == 0 or k in unsigned else -obs
                    for dst, x in zip(vals, [0] + ctrls, strict=True):
                        dst.append(signed - abs(x))
                for entry, seq in zip(columns, vals, strict=True):
                    ok &= record(entry, seq)
        check(ok == c["passes"], "metric gate")
        passed[k] = ok
    verify_bounds(entries, multiplicity)
    return passed


def events(answers, rec, j, forward, back):
    items = {}
    for k in (*forward, *back):
        keys = (
            ("native", "exchanged", "strict")
            if k in forward
            else ("eligible", "restored", "strict")
        )
        passed = {label: [set(), set()] for label in keys}
        for e in range(2):
            for i in range(48):

                def pair(key, e=e, i=i):
                    return tuple(answers[j, e, s, key][i] for s in range(2))

                if pair("base") != (0, 3):
                    continue
                if k in back and i not in items[forward[0]]["strict"][e]:
                    continue
                passed[keys[0]][e].add(i)
                src, dst = ((0, 3), (3, 0)) if k in forward else ((3, 0), (0, 3))
                if pair(k) != dst:
                    continue
                passed[keys[1]][e].add(i)
                if pair(k + "_rot1") == pair(k + "_rot2") == src:
                    passed["strict"][e].add(i)
        items[k] = passed
        for label, (x, y) in passed.items():
            idx = sorted(x & y)
            meta = rec["exchange"][k][label]
            check(
                meta["lists"][j] == idx
                and meta["counts"][j] == [len(x), len(y)]
                and meta["both"][j]
                == [sum(i < 24 for i in idx), sum(i >= 24 for i in idx)],
                "item agreement",
            )
    return {
        k: {tag: sorted(x & y) for tag, (x, y) in labels.items()}
        for k, labels in items.items()
    }


def trial(root, name, seen, design=p, handler=reconstruct):
    m, rep = experiment(name), experiment(name + "_report")
    path = root / m.NAME
    rec = rep.report(path)
    check(rec == preflight.read(path / "report.json"), "report drift")
    rows, z, _ = a.report.base.raw(path, m, rep.FROZEN)
    digest = include(seen, rows)
    answers, scores, winners = a.collect(rows, z, rec)
    frames = []
    for j, t in enumerate(rec["tests"]):
        opts = {
            "multiplicity": getattr(design, "MULTIPLICITY", 30),
            "unsigned": getattr(design, "UNSIGNED", ()),
        }
        g = metrics(scores, t["effects"]["score"], j, handler, **opts)
        w = metrics(winners, t["effects"]["winner"], j, handler, **opts)
        check(
            set(experiment(design.NAME.split("-")[0] + "_report").TESTS)
            == set(g)
            == set(w),
            "contrast coverage",
        )
        shifts = events(answers, rec, j, design.FORWARD, design.BACK)
        joint = {k: g[k] and w[k] for k in g}
        strict = {
            k: joint[k] and {i // 24 for i in v["strict"]} == {0, 1}
            for k, v in shifts.items()
        }
        qualified = [k for k in shifts if strict[k] and strict[design.FORWARD[0]]]
        check(
            t["both"] == joint
            and t["strict"] == strict
            and qualified == t["qualified"],
            "joint gates",
        )
        frames.append(
            {
                "score": g,
                "winner": w,
                "both": joint,
                "strict": strict,
                "qualified": qualified,
                "moves": shifts,
            }
        )
    return {
        "report": lab_plan.digest(rec),
        "rules": rep.FROZEN,
        "rows": len(rows),
        "scores": lab_plan.digest(z),
        "lists": digest,
        "raw": [
            lab_plan.digest(preflight.read(path / f"part-{i}.json")) for i in range(3)
        ],
        "frames": frames,
    }


def audit(root, names=CURRENT, design=p, handler=reconstruct, seen=None):
    if seen is None:
        seen = history()
    trials = {experiment(k).NAME: trial(root, k, seen, design, handler) for k in names}
    first, second = trials.values()
    result = []
    for x, y in zip(first["frames"], second["frames"], strict=True):
        matched = {
            tag: [k for k in x[tag] if x[tag][k] and y[tag][k]]
            for tag in ("score", "winner", "both", "strict")
        }
        matched["qualified"] = [k for k in x["qualified"] if k in y["qualified"]]
        result.append(matched)
    return {
        "disjoint_since_36": len(seen),
        "vectors": sum(t["rows"] * len(design.ARMS) for t in trials.values()),
        "replication": result,
        "trials": trials,
    }


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent), indent=2))
