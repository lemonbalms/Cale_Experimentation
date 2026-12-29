"""Rebuild all factorial contrasts by row IDs and follow strict choices across cells."""

import json
from pathlib import Path
from statistics import mean

from experiments.cale import causal_writeparts as p
from experiments.cale import causal_writeparts_report as report
from experiments.cale import joint_audit as old
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

axis = old.axis
CURRENT = ("writeparts", "writecheck")


def history():
    previous = old.history()
    for k in old.CURRENT:
        group = {tuple(sorted(r["list"])) for r in old.old.experiment(k).rows()}
        check(len(group) == 48 and not previous & group, "overlap")
        previous.update(group)
    check(len(previous) == 3792, "coverage")
    return previous


def ideal_by_id(rows, blocks):
    indices = {
        r["id"]: (r["block"], r["style"] // 2, "R1", r["suffix"])
        for r in rows
        if r["k"] == 1 and not r["left"]
    }
    output = {}
    for b in blocks:
        for i, key in enumerate(b["ids"]):
            if key in indices:
                output[indices[key]] = {k: v[i] for k, v in b["unrounded"].items()}
    check(len(output) == 192, "R1 measures")
    return output


def verify(v, ref, e, entry):
    def x(label):
        return old.particle(v, e, label)

    def rot(label):
        return old.particle(ref, e, label)

    delta = old.diff
    raw = {"loss": [], "total": [], "f0": [], "g0": [], "f1": [], "g1": []}
    for group in ("target", "ctrl1", "ctrl2"):
        clean = x("pair00_" + group)
        f = x("pair10_" + group)
        g = x("pair01_" + group)
        both = x("four_" + group)
        for name, d in (
            ("loss", delta(x("base"), both)),
            ("total", delta(clean, both)),
            ("f0", delta(clean, f)),
            ("g0", delta(clean, g)),
            ("f1", delta(g, both)),
            ("g1", delta(f, both)),
        ):
            raw[name].append(d)

    for name, start in (
        ("total", "00"),
        ("f0", "00"),
        ("g0", "00"),
        ("f1", "01"),
        ("g1", "10"),
    ):
        for tag in ("rot1", "rot2"):
            raw[name].append(
                delta(rot("pair" + start + "_target"), rot(tag + "_" + name))
            )

    def zipdiff(a, b, absolute=False):
        return [
            delta(u, list(map(abs, w)) if absolute else w)
            for u, w in zip(a, b, strict=True)
        ]

    raw["interaction"] = (
        zipdiff(raw["f1"], raw["f0"]) + zipdiff(raw["g1"], raw["g0"])[3:]
    )
    for key in ("f0", "f1", "g0", "g1", "interaction"):
        raw["minus_" + key] = [old.flip(s) for s in raw[key]]
    for i in "01":
        for j in "01":
            for a, b in (("f", "g"), ("g", "f")):
                raw[a + "_over_" + b + i + j] = zipdiff(raw[a + i], raw[b + j], True)
    check(set(raw) == set(entry["tests"]), "missing contrasts")
    check(abs(mean(x("base")) - entry["base"]["ci"][1]) < 1e-10, "reference")
    for key, data in raw.items():
        labels = ("erase", "ctrl1", "ctrl2", "rot1", "rot2", "rot1_g", "rot2_g")[
            : len(data)
        ]
        t = entry["tests"][key]
        check(set(t["tests"]) == {"effect", *labels[1:]}, "control coverage")
        axis.verify_test(t, data[0], dict(zip(labels, data, strict=True)))
    return sum(len(d) for d in raw.values())


def transitions(rows, z, report_data):
    selected = [r for r in rows if r["k"] == 1 and not r["left"]]

    def answer(r, arm):
        top = old.old.winner(z[arm][r["id"]])
        return 4 if top < 0 else r["list"].index(r["options"][top])

    pairs = {
        "loss": ("base", "four_target"),
        "replay": ("pair00_target", "replay_four"),
        "restore": ("base", "restore"),
    }
    for key, (x, y) in p.EDGES.items():
        pairs[key] = (p.cell(x), p.cell(y))
    result = {}
    for key, (x, y) in pairs.items():
        matrix = [[0] * 5 for _ in range(5)]
        for r in selected:
            matrix[answer(r, x)][answer(r, y)] += 1
        check(sum(map(sum, matrix)) == 192, "choice coverage")
        for k, actual in (
            (x, list(map(sum, matrix))),
            (y, list(map(sum, zip(*matrix, strict=True)))),
        ):
            expected = [
                sum(s[0][i] for e in report_data["positions"][k] for s in e)
                for i in range(5)
            ]
            check(actual == expected, "wrong position counts")
        result[key] = {
            "matrix": matrix,
            "changed": 192 - sum(m[i] for i, m in enumerate(matrix)),
            "gained": sum(m[3] for m in matrix) - matrix[3][3],
            "lost": sum(matrix[3]) - matrix[3][3],
        }
    check(
        result["total"] == result["replay"] and result["restore"]["changed"] == 0,
        "transitions",
    )
    return result


def verify_trial(root, k, seen):
    model = old.old.experiment(k)
    path = root / model.NAME
    rec = old.old.experiment(k + "_report").report(path)
    check(rec == preflight.read(path / "report.json"), "report changes")
    rows, z, _, logs = report.a.raw(
        path, model, rec["rules"], arms=p.ARMS, replays=p.REPLAYS
    )
    old.old.check_rows(rows, k)
    group = {tuple(sorted(r["list"])) for r in rows}
    check(len(group) == 48 and not seen & group, "new inputs")
    seen.update(group)
    axis.writer.dose.grid.verify_positions(old.old.counts(rows, z, k), rec["positions"])
    gaps, winners = axis.previous(rows, z)
    proj = axis.writer.read_projection(path, rows)
    ideal = ideal_by_id(rows, logs)
    tested = 0
    for e, end in enumerate(("find", "choose")):
        for tag, v in (
            ("signal", proj),
            ("unrounded", ideal),
            ("score", gaps),
            ("winner", winners),
        ):
            tested += verify(
                v, proj if tag == "unrounded" else v, e, rec["cells"][tag][end]
            )
    return {
        "lists": lab_plan.digest(sorted(group)),
        "report": lab_plan.digest(rec),
        "rules": rec["rules"],
        "raw": [
            lab_plan.digest(preflight.read(path / f"part-{i}.json")) for i in range(3)
        ],
        "scores": rec["scores"],
        "rows": len(rows),
        "arms": len(z),
        "contrasts": tested,
        "r1": transitions(rows, z, rec),
        "passed": rec["passed"],
    }


def audit(root):
    seen = history()
    trials = {old.old.experiment(k).NAME: verify_trial(root, k, seen) for k in CURRENT}
    example = next(iter(trials.values()))
    passed = {
        m: [k for k in tests if all(t["passed"][m][k] for t in trials.values())]
        for m, tests in example["passed"].items()
    }
    factors = [
        k
        for k in ("f", "g", "minus_f", "minus_g")
        if all(k in u for u in passed.values())
    ]
    return {
        "disjoint_since_36": len(seen),
        "score_vectors": sum(t["rows"] * t["arms"] for t in trials.values()),
        "replicated": passed,
        "downstream_candidates": factors,
        "trials": trials,
    }


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent), indent=2))
