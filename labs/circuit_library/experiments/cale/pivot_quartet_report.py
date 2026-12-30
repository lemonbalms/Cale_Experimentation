"""One statistical unit per prefix. Average reciprocal rival choices inside each unit."""

import json
import re

import numpy as np

from experiments.cale import pivot_axis_report as base
from experiments.cale import pivot_gate as gates
from experiments.cale import pivot_quartet as p
from experiments.cale import trio_stats
from experiments.cale.causal_stats import check

ARMS = (*p.ARMS, "natural")
I = {k: i for i, k in enumerate(ARMS)}
IDENTITY = ("included", "excluded", "adjusted", "contrast")
CENTER = ("center.lead", "center.lead.over", "center.relative", "center.relative.over")


def read(root, name):
    study = p.Study(name)
    rows, hashes, weights, fit, sentinel = base.read(
        root, study=study, key="quartet", width=2
    )
    prev = p.preflight.read(p.ROOT / "pivot-midpoint.json")
    fp = {}
    original = base.raw.read(p.ROOT / "pivot-344/midpoint-0.json", fp)
    check(
        fp.items() <= prev["hashes"].items()
        and weights == prev["weights"]
        and fit == prev["fit"]
        and sentinel == original["natural"][:4],
        "identity of sentinels",
    )
    for r in rows:
        e = r["endpoints"]
        check(
            len(e) == 4
            and all(re.fullmatch("[0-9a-f]{64}", x) for x in e)
            and e[0] == e[-1],
            "projection restoration",
        )
    return rows, hashes


def geometry(rows):
    m = np.asarray([[v[1] for v in r["reads"]] for r in rows])
    check(
        m.shape == (96, 6, 16, 2, 2, 3)
        and np.isfinite(m).all()
        and not m[..., [0, 2]].any()
        and (m[..., 1] > 0).all(),
        "unintended value intervention",
    )
    d = np.array([r["distances"] for r in rows])
    a = np.array([r["partners"] for r in rows])
    check(
        d.shape == (96, 16, 4)
        and a.shape == (96, 3, 3, 4)
        and np.isfinite(d).all()
        and np.isfinite(a).all()
        and (d >= 0).all()
        and (a >= 0).all()
        and not d[:, [0, -1]].any(),
        "output motion",
    )
    return {
        "missing": int((d[:, 1:-1] == 0).sum() + (a == 0).sum()),
        "mean": dict(zip(p.ARMS, d.mean((0, 2)).tolist(), strict=True)),
        "min_partner_change": float(a.min()),
    }


def decode(words, rows, cue):
    # Trial slots 0..3 are four recipients, NOT two directions by two cues.
    n = len(words)

    def array(k):
        a = np.array([row["scores"][k] for row in rows])
        return a.reshape(n, len(ARMS), 4, a.shape[-1])

    ids = array("top")
    scores = array("values")
    letters = array("letters")
    endings = np.array([[ord(w[-1]) - 65 for w in quartet] for quartet in words])
    start = np.array([[ord(w[0]) - 65 for w in quartet] for quartet in words])
    check(
        all(len(set(line)) == 4 for line in endings) and (start == start[:, :1]).all(),
        "quartet layout",
    )
    correct = endings if cue == "last" else start
    win = scores[..., 0] > scores[..., 1]
    top = ids[..., 0] - 32

    def select(vals, indices):
        return np.take_along_axis(vals, indices[:, None, :, None], axis=-1)[..., 0]

    own = select(letters, correct) - np.where(
        top == correct[:, None], scores[..., 1], scores[..., 0]
    )
    won = (win & (top == correct[:, None])).astype(int)
    check(np.array_equal(won, own > 0), "strict winner")
    letter_wins = ((top[..., None] == np.arange(26)) & win[..., None]).astype(int)

    def ordered(a):
        return np.stack(
            [select(a, np.roll(endings, -j, axis=1)) for j in range(4)], axis=-1
        )

    return {
        "gap": own,
        "won": won,
        "ties": ~win,
        "top": np.where(win, ids[..., 0], -1),
        "scores": ordered(letters),
        "wins": ordered(letter_wins),
        "all": letters.sum(-1),
        "all_wins": letter_wins.sum(-1),
    }


def identity(v, first):
    # 2*selected minus the other two rivals, summed over all three choices.
    # A fixed vector of output-letter preferences has exactly zero contribution.
    arm = v[:, first : first + 3, :, 1:]
    chosen = np.diagonal(arm, axis1=1, axis2=3).sum(-1)
    return 3 * chosen - arm.sum((1, 3))


def contrasts(x, metric):
    scoring = metric == "margin"
    v = x["scores" if scoring else "wins"]
    lead = x["gap" if scoring else "won"]
    rival = v[..., 1:].sum(-1)
    outside = x["all" if scoring else "all_wins"] - v.sum(-1)
    own = v[..., 0]
    relative = rival - 3 * own

    def diff(q, k, a, b):
        return q[:, I[k + a]] - q[:, I[k + b]]

    included, without, ctrl = [identity(v, j) for j in (1, 4, 9)]
    # Return [prefix,receiver] arrays. Integer win terms keep their original units.
    tests = {
        "included": (included, 6),
        "excluded": (-without, 6),
        "adjusted": (included - ctrl, 6),
        "contrast": (included - without, 6),
        "zero.natural": (lead[:, I["zero"]] - lead[:, -1], 1),
        "rivals.lead": (diff(lead, "", "center", "rivals"), 1),
        "rivals.relative": (diff(relative, "", "rivals", "center"), 3),
        "above_outside": (diff(22 * rival - 3 * outside, "", "center", "zero"), 66),
        "outside_above_own": (diff(outside - 22 * own, "", "center", "zero"), 22),
    }
    for k in ("center", "clean"):
        for label, arr, sign, divisor in (
            ("lead", lead, -1, 1),
            ("relative", relative, 1, 3),
        ):
            a = sign * diff(arr, "", k, "zero")
            b = sign * (
                arr[:, I["ctrl.center" if k == "center" else "clean"]]
                - arr[:, I["ctrl.zero"]]
            )
            tests[k + "." + label] = (a, divisor)
            tests[k + "." + label + ".over"] = (a - b, divisor)
    return tests


def terms(data):
    tests, scales, slots = {}, {}, {}
    for metric in ("margin", "wins"):
        panels = {cue: contrasts(x, metric) for cue, x in data.items()}
        for k in panels["last"]:
            a, denom = panels["last"][k]
            b, other = panels["first"][k]
            check(denom == other and a.shape == b.shape == (96, 4), "denominator")
            for part, rows in (("last", a), ("first", b), ("cue", a - b)):
                if part == "cue" and k not in IDENTITY + CENTER:
                    continue
                name = f"{part}.{k}.{metric}"
                scale = denom * 4
                values = rows.sum(1)
                tests[name] = (values / scale if metric == "margin" else values, 0)
                scales[name] = 1 if metric == "margin" else scale
                slots[name] = (rows.mean(0) / denom).tolist()
    check(len(tests) == 84 and len(tests) * 2 <= p.FAMILY, "contrast count")
    return tests, scales, slots


def verdict(ok, tests):
    out = {"valid": ok}
    for metric in ("margin", "wins"):

        def passes(group, names, metric=metric):
            return ok and all(tests[f"{group}.{k}.{metric}"]["pass"] for k in names)

        for k, keys in (("identity", IDENTITY), ("penalty", CENTER)):
            primary = passes(
                "last", keys + (("zero.natural",) if k == "penalty" else ())
            )
            out[k + "." + metric] = primary
            out["cue." + k + "." + metric] = primary and passes("cue", keys)
        for k in (
            "above_outside",
            "outside_above_own",
            "rivals.lead",
            "rivals.relative",
        ):
            out[k + "." + metric] = passes("last", (k,))
    return out


def grade(words, inputs):
    data = {}
    audit = {}
    for cue, rows in inputs.items():
        x = decode(words, rows, cue)
        data[cue] = x
        gate = {}
        for label in ("clean", "natural"):
            i = I[label]
            gate[label] = [
                gates.grade_pair(
                    {
                        "native": x["won"][:, i, None, j : j + 2],
                        "gap": x["gap"][:, i, None, j : j + 2],
                    },
                    0,
                )
                for j in (0, 2)
            ]
        summary = {
            name: {
                "gap": float(x["gap"][:, i].mean()),
                "correct": int(x["won"][:, i].sum()),
                "ties": int(x["ties"][:, i].sum()),
                "rival_wins": int(x["wins"][:, i, :, 1:].sum()),
                "relative": float(
                    (x["scores"][:, i, :, 1:].mean(-1) - x["scores"][:, i, :, 0]).mean()
                ),
            }
            for name, i in I.items()
        }
        audit[cue] = {"gate": gate, "geometry": geometry(rows), "scores": summary}
    ok = all(
        not v["geometry"]["missing"]
        and all(t["pass"] for pair in v["gate"].values() for t in pair)
        for v in audit.values()
    )
    tests, scales, slots = terms(data)
    results = trio_stats.evaluate(tests, family=p.FAMILY)
    return {
        "audit": audit,
        "tests": results,
        "denominators": scales,
        "by_receiver": slots,
        "verdict": verdict(ok, results),
    }


def main(root=p.ROOT):
    raw = {cue: read(root, cue) for cue in p.GROUPS}
    cohorts = {
        key: grade(words, {k: v[0][96 * i : 96 * (i + 1)] for k, v in raw.items()})
        for i, (key, words) in enumerate(zip(("A", "B"), p.groups(), strict=True))
    }
    return {
        "plan": p.frozen()["plan"],
        "family": p.FAMILY,
        "hashes": {k: v[1] for k, v in raw.items()},
        "cohorts": cohorts,
        "repeated": {
            k: all(c["verdict"][k] for c in cohorts.values())
            for k in cohorts["A"]["verdict"]
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
