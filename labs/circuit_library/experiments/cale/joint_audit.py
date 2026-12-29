"""Independently reassemble triple controls, gated-write effects and interactions."""

import json
from pathlib import Path
from statistics import mean

from experiments.cale import axis_audit as axis
from experiments.cale import causal_headjoint_report as report
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

old = axis.old
p = report.p
CURRENT = ("headjoint", "jointcheck")


def history():
    seen = axis.history()
    for k in axis.CURRENT:
        group = {tuple(sorted(r["list"])) for r in old.experiment(k).rows()}
        check(len(group) == 48 and not seen & group, "past overlap")
        seen.update(group)
    check(len(seen) == 3696, "history coverage")
    return seen


def diff(x, y):
    return [a - b for a, b in zip(x, y, strict=True)]


def flip(x):
    return [-u for u in x]


def particle(data, e, k):
    return [data[b, e, "R1", 1][k] - data[b, e, "R1", 0][k] for b in range(48)]


def compare(t, v):
    controls = dict(zip(report.a.STUDY[: len(v)], v, strict=True))
    check(set(t["tests"]) == set(controls) - {"erase"} | {"effect"}, "control count")
    axis.verify_test(t, v[0], controls)


def verify(data, e, cell):
    ref = particle(data, e, "base")
    check(abs(mean(ref) - cell["base"]["ci"][1]) < 1e-10, "native contrast")
    runs = {}
    for g in p.BLOCKS:
        names = [g + "_" + h for h in p.SETS]
        natural = [particle(data, e, k) for k in names]
        fixed = [particle(data, e, "fixed_" + k) for k in names]
        tests = cell["groups"][g]["tests"]
        losses = [diff(ref, z) for z in natural]
        compare(tests["loss"], losses)
        compare(tests["fixed"], [diff(ref, z) for z in fixed])
        compensation = [diff(a, b) for a, b in zip(natural, fixed, strict=True)]
        compensation.extend(
            diff(natural[0], particle(data, e, k + "_" + g)) for k in ("rot1", "rot2")
        )
        compare(tests["compensation"], compensation)
        compare(tests["amplification"], [flip(a) for a in compensation])
        runs[g] = losses
    for g in ("one", "three"):
        compare(
            cell["excess"][g],
            [diff(x, y) for x, y in zip(runs["four"], runs[g], strict=True)],
        )
    interaction = [
        diff(diff(x, y), z)
        for x, y, z in zip(runs["four"], runs["one"], runs["three"], strict=True)
    ]
    compare(cell["positive"], interaction)
    compare(cell["negative"], [flip(x) for x in interaction])


def before(rows, logs):
    byid = {r["id"]: r for r in rows}
    data = {}
    for b in logs:
        for j, rid in enumerate(b["ids"]):
            r = byid[rid]
            if r["left"] or r["k"] != 1:
                continue
            key = (r["block"], r["style"] // 2, "R1", r["suffix"])
            data[key] = {k: v[j] for k, v in b["incoming"].items()}
    check(len(data) == 192, "input coverage")
    return data


def transitions(rows, z):
    """Count actual R1 changes, including moves to or from a tie, on the same items."""
    _, choices = report.grid.counts(rows, z)
    pairs = [
        ("base", "four_target"),
        ("base", "four_ctrl1"),
        ("base", "four_ctrl2"),
        ("four_target", "fixed_four_target"),
        ("fixed_four_target", "replay_four"),
        ("base", "restore"),
    ]
    result = {}
    for a, b in pairs:
        x, y = (choices[k][:, :, :, 0] for k in (a, b))
        table = [[0] * 5 for _ in range(5)]
        for r in rows:
            if r["left"] or r["k"] != 1:
                continue

            def position(key, r=r):
                i = old.winner(z[key][r["id"]])
                return 4 if i < 0 else r["list"].index(r["options"][i])

            table[position(a)][position(b)] += 1
        changed = int((x != y).sum())
        gained = int(((x != 3) & (y == 3)).sum())
        lost = int(((x == 3) & (y != 3)).sum())
        check(
            sum(map(sum, table)) == 192
            and changed == 192 - sum(t[i] for i, t in enumerate(table))
            and gained == sum(t[3] for t in table) - table[3][3]
            and lost == sum(table[3]) - table[3][3],
            "inconsistent transitions",
        )
        result[a + "/" + b] = {
            "changed": changed,
            "gained": gained,
            "lost": lost,
            "counts": table,
        }
    return result


def audit(root):
    seen = history()
    trials = {}
    total = 0
    for i, k in enumerate(CURRENT, 110):
        m = old.experiment(k)
        path = root / m.NAME
        check(m.NAME == f"{k}-{i}", "trial")
        rec = old.experiment(k + "_report").report(path)
        check(rec == preflight.read(path / "report.json"), "changed results")
        rows, z, _, logs = report.a.raw(
            path,
            m,
            rec["rules"],
            arms=m.ARMS,
            replays=[(g + "_target", "replay_" + g) for g in p.BLOCKS],
        )
        old.check_rows(rows, k)
        group = {tuple(sorted(r["list"])) for r in rows}
        check(len(group) == 48 and not seen & group, "list reuse")
        seen.update(group)
        axis.writer.dose.grid.verify_positions(old.counts(rows, z, k), rec["positions"])
        gaps, wins = axis.previous(rows, z)
        signal = axis.writer.read_projection(path, rows)
        entry = before(rows, logs)
        pre = {}
        for e, end in enumerate(axis.writer.ENDINGS):
            for tag, data in (("signal", signal), ("score", gaps), ("winner", wins)):
                verify(data, e, rec["cells"][tag][end])
            pre[end] = {}
            for g in p.BLOCKS:
                name = g + "_target"
                incoming = diff(particle(entry, e, "base"), particle(entry, e, name))
                fixed = diff(
                    particle(signal, e, "base"), particle(signal, e, "fixed_" + name)
                )
                pre[end][g] = {
                    "input": mean(incoming),
                    "fixed": mean(fixed),
                    "max_rounding": max(map(abs, diff(incoming, fixed))),
                }
        trials[m.NAME] = {
            "lists": lab_plan.digest(sorted(group)),
            "report": lab_plan.digest(rec),
            "scores": rec["scores"],
            "rules": rec["rules"],
            "rows": len(rows),
            "arms": len(z),
            "pre": pre,
            "r1_transitions": transitions(rows, z),
            "raw": [
                lab_plan.digest(preflight.read(path / f"part-{j}.json"))
                for j in range(3)
            ],
            "passed": rec["passed"],
        }
        total += len(z) * len(rows)
    return {"disjoint_since_36": len(seen), "score_vectors": total, "trials": trials}


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent), indent=2))
