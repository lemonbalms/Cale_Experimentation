"""Count historical counterfactuals, requiring all original vocabulary scores."""

import json

import numpy as np

from experiments.cale import pivot_initials_capsule as c
from experiments.cale import pivot_initials_report as report
from experiments.cale.causal_stats import check

v = c.v
TOKENS = [
    "361e1a6e4ed9ac62b0e4cb7fe86ab44cb21f2885f0ddd8c26a2d5235c46b34dd",
    "9c8f11c04b8abc290c7bdf0f495fc7e6f49670c5856ff2e5077a2008b9d6b3bc",
    "fc74b77fc03b4225db299f5ea707401896451a1c11c5407b4444d34475e6eafb",
]


def load(root):
    vector, manifest = c.load(root)
    model, hashes = c.bundle(root)
    check(
        np.array_equal(model, vector) and hashes == manifest["shards"],
        "independent reconstruction",
    )
    arrays = []
    selected = []
    sources = []
    # Rows are kept in identical paired order on both sides.
    for job in range(3):
        raw = (root / f"pivot-743/chain-{job}.json").read_bytes()
        obj = json.loads(raw)
        ref = json.loads((root / f"pivot-738/chain-{job}.json").read_bytes())
        check(
            obj["job"] == job
            and obj["spec"] == c.spec()
            and obj["tokens"] == TOKENS[job]
            and all(ref[k] == obj[k] for k in ("source", "weights", "prior"))
            and len(obj["rows"]) == 32
            and len(obj["fold"])
            == obj["permutation_layers"]
            == obj["undo_layers"]
            == 40
            and obj["direction"] == manifest["weights"],
            "identity",
        )
        for i, (a, f, q, t) in enumerate(obj["fold"]):
            check(
                a == q + 1 == 32 * (3 + (i >= 34) * len(c.EDITS))
                and f == 1
                and 0 <= t <= a,
                "audit",
            )
        present = []
        rows = []
        for i, (prior, key) in enumerate(
            zip(c.anchors(root, job), c.HISTORY, strict=True)
        ):
            part, n = c.layout(*key)
            labels = v.prior.labels(part, n, job)
            present.append(
                ["U" not in word for pair in part.words(n)[job::3] for word in pair]
            )
            for s in range(2):
                row = obj["rows"][i * 2 + s]
                a = np.asarray(row["scores"])
                check(
                    row["ids"] == prior["ids"] == labels.tolist()
                    and a.shape == (len(c.ARMS), 64, 13)
                    and np.isfinite(a).all()
                    and v.prior.old.valid(row["nativeHash"])
                    and np.array_equal(a[-1], a[c.ARMS.index("late")]),
                    "paired outputs",
                )
                v.prior.scores(a[:, :, :9], labels, c.ARMS)
                if not s:
                    check(
                        row["nativeHash"] == prior["nativeHash"]
                        and np.array_equal(
                            a[0, :, :9], np.array(prior["scores"][0])[:, :9]
                        ),
                        "original",
                    )
                for l, letter in enumerate("UCAD"):
                    token = ord(letter) - 33
                    val = a[..., 9 + l]
                    check(
                        np.where(
                            a[..., 3] == token, a[..., 5] == val, val <= a[..., 6]
                        ).all()
                        and ((a[..., 4] != token) | (a[..., 6] == val)).all(),
                        "fixed target",
                    )
                    for t in range(3):
                        check(
                            ((labels[:, t] != token) | (val == a[..., t])).all(),
                            "alias",
                        )
                rows.append(a)
        arrays.append(rows)
        selected.append(present)
        sources.append(v.sha(raw))
    # [cohort, style, arm, job x block x panel x group x position, score]
    y = (
        np.asarray(arrays)
        .reshape(3, 4, 4, 2, len(c.ARMS), 64, 13)
        .transpose(1, 3, 4, 0, 2, 5, 6)
        .reshape(4, 2, len(c.ARMS), 768, 13)
    )
    mask = (
        np.asarray(selected).reshape(3, 4, 4, 64).transpose(1, 0, 2, 3).reshape(4, 768)
    )
    check(mask.sum(1).tolist() == [554, 608, 578, 578], "absent letters")
    return (
        y,
        mask,
        {"spec": c.spec(), "sources": sources, "direction": manifest, "tokens": TOKENS},
    )


def summarize_case(n, d, z):
    x, y, t = map(report.identity, (n, d, z))
    orig, goal, actual = map(report.stats.wins, (n, d, z))
    old = x == 52
    new = t == 52
    moved = (x != y) & (x >= 0) & (y >= 0)
    drift = (x != t) & (x >= 0) & (t >= 0)

    def ntrue(b):
        return int(b.sum())

    return {
        "won": ntrue(actual),
        "gained": ntrue(~orig & actual),
        "lost": ntrue(orig & ~actual),
        "ties": ntrue(t < 0),
        "U": ntrue(new),
        "C": ntrue(t == 34),
        "kept": ntrue(old & new),
        "newU": ntrue(new & ~old),
        "oldToC": ntrue(old & (t == 34)),
        "oldCorrect": ntrue(old & actual),
        "oldTies": ntrue(old & (t < 0)),
        "same": ntrue((t == y) & (t >= 0)),
        "changes": ntrue(moved),
        "matched": ntrue(moved & (t == y)),
        "extra": ntrue(~moved & drift),
        "different": ntrue(moved & drift & (t != y)),
        "sameCorrectness": ntrue(goal == actual),
    }


def summarize(y, select):
    n = int(select.sum())
    tab = {k: a[:, select] for k, a in zip(c.ARMS, y.swapaxes(0, 1), strict=True)}
    tab["donor"] = tab["native"][::-1]
    for k in c.SITES:
        tab["~" + k] = tab[k][::-1]
    sides = []
    for s in (0, 1):
        origin = tab["native"][s]
        target = tab["donor"][s]
        gap = {k: a[s, :, 9] - a[s, :, 10] for k, a in tab.items()}
        rec = {}
        for label in ("donor", "late"):
            den = np.square(gap["native"] - gap[label]).sum()
            check(den > 0, "nonzero change")
            rec[label] = {
                k: float(1 - np.square(v - gap[label]).sum() / den)
                for k, v in gap.items()
            }
        rows = {k: summarize_case(origin, target, z[s]) for k, z in tab.items()}
        to_late = {
            k: summarize_case(origin, tab["late"][s], z[s]) for k, z in tab.items()
        }
        f = rec["late"]
        sides.append(
            {
                "values": rec,
                "choices": rows,
                "towardLate": to_late,
                "mean": f["mean"] > max(0.5, f["rest"], f["rotation"], f["negative"]),
                "axis": f["axis"] > max(0.5, f["rotation"]) and f["rest"] < 0.5,
            }
        )
    return {"n": n, "sides": sides}


def run(root):
    y, absent, meta = load(root)
    results = {}
    for key, allow in [("absent", absent), ("all", np.ones_like(absent))]:
        groups = [summarize(row, m) for row, m in zip(y, allow, strict=True)]
        both = summarize(
            y.transpose(1, 2, 0, 3, 4).reshape(2, len(c.ARMS), -1, 13), allow.flatten()
        )
        results[key] = {
            "groups": groups,
            "pooled": both,
            "passed": {
                name: all(s[name] for g in groups for s in g["sides"])
                for name in ("mean", "axis")
            },
        }
    check(
        [k["sides"][0]["choices"]["native"]["U"] for k in results["absent"]["groups"]]
        == [11, 11, 7, 16],
        "all prior errors",
    )
    return {**meta, **results, "arms": list(c.ARMS)}


if __name__ == "__main__":
    a = run(c.ROOT)
    report.stats.write(c.ROOT / "pivot-initials-replay.json", a)
    print(a["absent"]["passed"])
    for k in ("native", "donor", "late", "mean"):
        print(k, a["absent"]["pooled"]["sides"][0]["choices"][k])
