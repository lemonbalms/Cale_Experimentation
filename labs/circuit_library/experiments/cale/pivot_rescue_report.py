"""Validate complete item roles, screen alignment and all exact restoration checks."""

import json
import math
import re

import numpy as np

from experiments.cale import pivot_gate, trio_stats
from experiments.cale import pivot_rescue as p
from experiments.cale import pivot_screen_report as screen
from experiments.cale.causal_stats import check


def validate(row):
    e = row["endpoints"]
    check(
        len(e) == 5
        and all(re.fullmatch("[a-f0-9]{64}", d) for d in e)
        and e[0] == e[4]
        and e[1] == e[3]
        and len(set(e)) == 3,
        "projection",
    )
    d = np.asarray(row["dose"])
    check(
        d.shape == (4, 3)
        and np.isfinite(d).all()
        and (d > 0).all()
        and (abs(d[:, 2] / d[:, 0] - 1) <= 0.0300001).all(),
        "control size",
    )
    check([z[0] for z in row["shared"]] == list(p.LAYERS), "layers")
    z = np.array([v[1] for v in row["shared"]])
    check(
        z.shape == (6, 3, 4)
        and np.isfinite(z).all()
        and (z >= 0).all()
        and np.array_equal(z[:, 0], z[:, 2]),
        "timing of omission",
    )
    screen.validate(row["scores"])
    for a in row["scores"].values():
        check(a[:4] == a[60:] and a[4:8] == a[56:60], "outcome repair")


def load(root, key, summary):
    expected = p.manifest(key, summary)
    panels = p.groups(key, summary)
    size = len(panels[0])
    records = {}
    natural = {}
    hashes = {}
    ref = p.preflight.read(p.ROOT / "pivot-350/carry-0.json")["fit"][2]["columns"]
    for job in range(3):
        path = root / f"pivot-{p.GROUPS[key][0]}/rescue-{job}.json"
        raw = screen.raw.read(path, hashes)
        batches = list(range(job, size * 2 // 16, 3))
        check(
            raw["meta"] == expected
            and raw["batches"] == batches
            and raw["job"] == job
            and raw["checkpoint"] == {"columns": ref},
            "job",
        )
        for k, b in zip(batches, raw["natural"], strict=True):
            screen.validate(b)
            natural[k] = b
        ids = [
            (16 * k + j, shift)
            for k in batches
            for j in range(16)
            for shift in ((1,) if key == "paired" else (1, 2, 3))
        ]
        for (item, s), r in zip(ids, raw["records"], strict=True):
            check(r["item"] == item and r["shift"] == s, "incorrect assignment")
            validate(r)
            records[item, s] = r
    return panels, natural, records, hashes


ARMS = (*p.ARMS, "native")
I = {k: j for j, k in enumerate(ARMS)}
ENDS = (*p.screen.ENDS, "average")
DROP = ("no_shared", *(f"drop{i}" for i in p.LAYERS))
PRIMARY = ("edit", "fixed", "free")


def decode(words, native, raw, offset, shift):
    n = len(words)
    rows = [raw[i, shift] for i in range(offset, offset + n)]

    def field(k):
        result = np.array([r["scores"][k] for r in rows]).reshape(n, 16, 4, -1)
        baseline = np.array(
            [
                native[i // 16][k][4 * (i % 16) : 4 * (i % 16 + 1)]
                for i in range(offset, offset + n)
            ]
        )
        return np.concatenate([result, baseline[:, None]], 1)

    ids = field("top")
    values = field("values")
    letters = field("letters")
    labels = np.array([[ord(w[-1]) - 65 for w in four] for four in words])
    check(all(len(set(row)) == 4 for row in labels), "duplicate endings")
    top = ids[..., 0] - 32
    strict = values[..., 0] > values[..., 1]

    def select(x, j):
        index = np.roll(labels, -j, axis=1)
        return np.take_along_axis(x, index[:, None, :, None], axis=-1)[..., 0]

    gap = select(letters, 0) - np.where(
        top == labels[:, None, :], values[..., 1], values[..., 0]
    )
    won = (top == labels[:, None, :]) & strict
    check(np.array_equal(won, gap > 0), "strict win")
    wins = (strict[..., None] & (top[..., None] == np.arange(26))).astype(int)

    def effect(x):
        v = 3 * select(x, shift) - sum(select(x, j) for j in (1, 2, 3))
        return v - v[:, :1]

    return {
        "gap": gap,
        "won": won,
        "ids": ids,
        "strict": strict,
        "letters": letters,
        "margin": effect(letters),
        "wins": effect(wins),
        "values": values,
        "dose": np.array([r["dose"] for r in rows]),
        "movement": np.array([[a[1] for a in r["shared"]] for r in rows]),
    }


def audit(x):
    d = x["dose"]
    drift = np.any(x["letters"][:, 0] != x["letters"][:, -1], -1)
    return {
        "projection_mean": d.mean((0, 1)).tolist(),
        "relative_error_max": float(np.max(abs(d[:, :, 2] / d[:, :, 0] - 1))),
        "unmoved": int((x["movement"][:, :, 0] == 0).sum()),
        "shared_mean": x["movement"][:, :, :2].mean((0, 3)).tolist(),
        "clean_different_letters": int(drift.sum()),
        "clean_different_top": int(
            (x["ids"][:, 0, :, 0] != x["ids"][:, -1, :, 0]).sum()
        ),
        "outcomes": {
            a: {
                "correct": int(x["won"][:, j].sum()),
                "ties": int((~x["strict"][:, j]).sum()),
                "gained": int((~x["won"][:, 0] & x["won"][:, j]).sum()),
                "lost": int((x["won"][:, 0] & ~x["won"][:, j]).sum()),
                "gap": float(x["gap"][:, j].mean()),
            }
            for j, a in enumerate(ARMS)
        },
    }


def effects(x, metric):
    # Four recipients per quartet. The three rival coefficients are +2,-1,-1.
    data = x[metric].sum(-1).reshape(96, 4, len(ARMS))
    y = {k: data[:, :, j] for k, j in I.items()}
    y["amplification"] = y["edit"] - y["fixed"]
    y["control.amplification"] = y["control"] - y["control.fixed"]
    return y


def terms(x):
    tests = {}
    display = {}
    for metric in ("margin", "wins"):
        y = effects(x, metric)
        display[metric] = {k: (v.mean(0) / 8).tolist() for k, v in y.items()}

        def add(label, z, units, metric=metric):
            tests[label + "." + metric] = (
                z / (8 * units) if metric == "margin" else z,
                0,
            )

        for j, k in enumerate(ENDS):

            def col(a, j=j, y=y):
                return y[a][:, j] if j < 4 else y[a].sum(1)

            units = 1 if j < 4 else 4
            for arm in PRIMARY:
                control = "control" if arm == "edit" else "control." + arm
                add(k + "." + arm, col(arm), units)
                add(k + "." + arm + ".adjusted", col(arm) - col(control), units)
            for arm in DROP:
                delta = col("edit") - col(arm)
                add(k + "." + arm + ".up", delta, units)
                add(k + "." + arm + ".down", -delta, units)
            if j < 4:
                add(k + ".amplification", col("amplification"), 1)
                add(
                    k + ".amplification.adjusted",
                    col("amplification") - col("control.amplification"),
                    1,
                )
        for name, z in (
            ("raw", y["amplification"]),
            ("adjusted", y["amplification"] - y["control.amplification"]),
        ):
            deficit = z[:, 1:] - z[:, :1]
            for j, k in enumerate(ENDS[1:]):
                add(
                    "boundary." + k + "." + name,
                    deficit[:, j] if j < 3 else deficit.sum(1),
                    1 if j < 3 else 3,
                )
    check(
        len(tests) == 232 and 2 * (len(tests) + 2 + len(DROP)) <= p.FAMILY,
        "testing budget",
    )
    return tests, display


def gate(x):
    result = []
    for k in ("clean", "native"):
        for j in range(4):
            for u in (0, 2):
                v = {
                    label: x[key][j::4, I[k], None, u : u + 2]
                    for label, key in (("native", "won"), ("gap", "gap"))
                }
                result.append(pivot_gate.grade_pair(v, 0))
    return all(r["pass"] for r in result)


def decisions(ok, tests):
    yes = {"valid": ok}
    for metric in ("margin", "wins"):

        def passes(key, metric=metric):
            return tests[key + "." + metric]["pass"]

        for group in ENDS:
            for k in PRIMARY:
                tag = group + "." + k
                yes[tag + "." + metric] = (
                    ok and passes(tag) and passes(tag + ".adjusted")
                )
            for k in DROP:
                for sign in ("up", "down"):
                    name = group + "." + k + "." + sign
                    yes[name + "." + metric] = yes[
                        group + ".edit." + metric
                    ] and passes(name)
        yes["boundary." + metric] = ok and all(
            passes("boundary." + k + "." + kind)
            for k in ENDS[1:]
            for kind in ("raw", "adjusted")
        )
        yes["uniform_amplification." + metric] = ok and all(
            passes(k + ".amplification" + suffix)
            for k in ENDS[:4]
            for suffix in ("", ".adjusted")
        )
    return yes


def paired(words, native, raw, offset):
    x = decode(words, native, raw, offset, 1)
    ok = gate(x)
    contrasts, display = terms(x)
    tests = trio_stats.evaluate(contrasts, family=p.FAMILY)
    return {
        "audit": audit(x),
        "means": display,
        "tests": tests,
        "verdict": decisions(ok, tests),
    }


def signs(x, y):
    a = int((x & ~y).sum())
    b = int((y & ~x).sum())
    n = a + b
    num = sum(math.comb(n, t) for t in range(a, n + 1))
    den = 2**n
    return {"for": a, "against": b, "p": num / den, "pass": num * 40 * p.FAMILY < den}


def state(r, xs, i):
    if r["tie"]:
        return "unstable"
    winner = r["top"][0]
    if not all(
        x["strict"][i, j, 0] and x["ids"][i, j, 0, 0] == winner
        for x in xs
        for j in (0, 16)
    ):
        return "unstable"
    return "positive" if winner == 32 else "error"


def case_table(rows, xs):
    cases = []
    for i, r in enumerate(rows):
        old = r["top"][0] - 32

        def outcomes(j, i=i, old=old):
            return {
                "winner": [
                    int(x["ids"][i, j, 0, 0]) if x["strict"][i, j, 0] else None
                    for x in xs
                ],
                "lead": [float(x["gap"][i, j, 0]) for x in xs],
                "vs_original": [
                    float(x["letters"][i, j, 0, 0] - x["letters"][i, j, 0, old])
                    for x in xs
                ]
                if 0 < old < 26
                else None,
            }

        cases.append(
            {
                "screen": r,
                "class": state(r, xs, i),
                "arms": {a: outcomes(j) for j, a in enumerate(ARMS)},
            }
        )
    return cases


def challenge(words, native, raw, offset, rows):
    xs = [decode(words, native, raw, offset, s) for s in (1, 2, 3)]
    cases = case_table(rows, xs)
    check([r["word"] for r in rows] == [w[0] for w in words], "A item")
    for x in xs[1:]:
        check(
            all(
                np.array_equal(x[k][:, 16], xs[0][k][:, 16])
                for k in ("letters", "ids", "values")
            ),
            "native drift",
        )
    strata = {}
    success = np.stack([x["won"][:, :, 0] for x in xs], axis=-1)
    for subset in ("error", "positive", "unstable", "screen_wrong", "all"):
        selected = np.array(
            [
                (not c["screen"]["tie"] and c["screen"]["lead"] < 0)
                if subset == "screen_wrong"
                else (subset == "all" or c["class"] == subset)
                for c in cases
            ]
        )
        v = success[selected]
        strata[subset] = {
            "n": int(selected.sum()),
            "arms": {
                k: {
                    "all": int(a.all(1).sum()),
                    "any": int(a.any(1).sum()),
                    "per_shift": a.sum(0).tolist(),
                    "gained": (a & ~v[:, 0]).sum(0).tolist(),
                    "lost": (~a & v[:, 0]).sum(0).tolist(),
                    "mean_lead": float(
                        np.stack([x["gap"][selected, j, 0] for x in xs]).mean()
                    )
                    if len(a)
                    else None,
                }
                for j, k in enumerate(ARMS)
                for a in [v[:, j]]
            },
        }
    stable = np.array([c["class"] == "error" for c in cases])
    wins = success[stable].all(2)
    tests = {
        k: signs(wins[:, I[reference]], wins[:, I[k]])
        for k, reference in (
            ("control", "edit"),
            ("control.free", "free"),
            *((k, "edit") for k in DROP),
        )
    }
    return {
        "audit": [audit(x) for x in xs],
        "strata": strata,
        "tests": tests,
        "cases": cases,
    }


def main(key, root=p.ROOT):
    summary = p.references(root)
    check(summary == screen.main(root), "screen replay")
    panels, native, raw, hashes = load(root, key, summary)
    if key == "paired":
        orig, _, _ = screen.read(root)
        for i, b in native.items():
            for j, w in enumerate(p.screen.batches()[i]):
                check(b["top"][j] == orig[w]["top"], "original ranking")
        reference = {}
        for job in range(3):
            shard = screen.raw.read(root / f"pivot-366/screen-{job}.json", reference)
            check(
                all(
                    native[i] == b
                    for i, b in zip(
                        shard["batches"][:16], shard["scores"][:16], strict=True
                    )
                ),
                "native score drift",
            )
    result = {}
    for j, (label, words) in enumerate(zip(("A", "B"), panels, strict=True)):
        args = words, native, raw, j * len(words)
        result[label] = (
            paired(*args)
            if key == "paired"
            else challenge(*args, summary["cohorts"][label]["cases"])
        )
    if key == "paired":
        verdict = {
            k: all(c["verdict"][k] for c in result.values())
            for k in result["A"]["verdict"]
        }
    else:
        verdict = {
            k: all(c["tests"][k]["pass"] for c in result.values())
            for k in result["A"]["tests"]
        }
    return {
        "plan": p.lab_plan.digest(p.PLAN),
        "family": p.FAMILY,
        "hashes": hashes,
        "cohorts": result,
        "repeated": verdict,
    }


if __name__ == "__main__":
    import sys

    print(json.dumps(main(sys.argv[1]), indent=2, allow_nan=False))
