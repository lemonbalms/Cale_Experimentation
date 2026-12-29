"""Verify all cohorts, hidden-state digests, natural choices and paired readouts."""

import importlib
import json
from collections import Counter
from itertools import permutations
from pathlib import Path

from experiments.cale import causal_gate_report as gate
from experiments.cale import lab_plan, preflight
from experiments.cale import role_audit as role
from experiments.cale.causal_stats import check

CURRENT = (
    "suffix",
    "flow",
    "reflow",
    "rivals",
    "rivalcheck",
    "template",
    "carrier",
    "retake",
)
TRIALS = tuple(name for name in CURRENT if name != "template")
RIVALS = ("rivals", "rivalcheck")


def experiment(key):
    return importlib.import_module("experiments.cale.causal_" + key)


def check_rows(rows, key):
    size = 32 if key == "suffix" else 16
    check(
        len(rows) == 48 * size and len({r["id"] for r in rows}) == len(rows),
        "cohort size",
    )
    labels = []
    for j in range(48):
        g = rows[j * size : (j + 1) * size]
        a = g[0]["list"]
        b = g[0]["options"]
        check(len(set(a)) == 4 and sorted(a) == sorted(b), "list")
        labels.append(tuple(a.index(v) for v in b))
        expected = [
            (e, f, v, l, k)
            for e in (0, 2)
            for f in (("original", "edge") if size == 32 else ("original",))
            for v in (0, 1)
            for l in (False, True)
            for k in (1, 4)
        ]
        for r, (e, f, v, l, k) in zip(g, expected, strict=True):
            rival = key in RIVALS
            values = [a[0], a[2], a[1], a[3]] if rival and v else a
            suffix = 1 if rival else v
            check(
                (r["style"], r["form"], r["left"], r["k"], r["suffix"])
                == (e, f, l, k, suffix)
                and (not rival or r["swap"] == v)
                and r["options"] == b
                and r["list"] == values
                and r["block"] == j
                and r["panel"] == j // 24,
                "factor mismatch",
            )
            side = "왼쪽" if l else "오른쪽"
            word = side + (" 끝" if f == "edge" else "") + ("에서", "부터")[suffix]
            ending = "숫자를 찾으세요." if not e else "수를 골라 주세요."
            lines = r["question"].splitlines()
            check(
                lines[1] == f"목록의 {word} {k}번째 {ending}"
                and lines[2] == "목록: [" + ", ".join(values) + "]",
                "prompt",
            )
            check(
                values[k - 1 if l else -k] == b[r["gold"]] == r["matched"]
                and values[-k if l else k - 1] == b[r["mirror"]]
                and "ABCD"[r["gold"]] == r["letter"],
                "label",
            )
    check(
        all(
            Counter(labels[j : j + 24]) == Counter(permutations(range(4)))
            for j in (0, 24)
        ),
        "panel",
    )


def winner(x):
    return x.index(max(x)) if x.count(max(x)) == 1 else -1


def counts(rows, scores, key):
    # Independently compute outcomes on fixed slots, including non-endpoint errors.
    data = {}
    for r in rows:
        if r["form"] != "original":
            continue
        side = "L" if r["left"] else "R"
        variant = r["swap" if key in RIVALS else "suffix"]
        name = f"{side}{r['k']}_{r['style'] // 2}_{variant}"
        d = data.setdefault(name, {})
        for arm, s in scores.items():
            selected = winner(s[r["id"]])
            slot = r["list"].index(r["options"][selected]) if selected >= 0 else 4
            d.setdefault(arm, [0, 0, 0, 0, 0])[slot] += 1
    check(
        len(data) == 16
        and all(sum(counts) == 48 for d in data.values() for counts in d.values()),
        "bad total",
    )
    return data


def crosscheck(data, report, key):
    for name, d in data.items():
        side = "left" if name[0] == "L" else "right"
        rank = int(name[1])
        e = int(name[3])
        ending = ("find", "choose")[e]
        j = int(name[5])
        gold = rank - 1 if side == "left" else 4 - rank
        if key in RIVALS:
            view = report["sides"][side]["views"][ending]["counts"][str(rank)][j]
            for arm, t in d.items():
                c = view[arm]
                check(
                    c["positions"] + [c["ties"]] == t and c["correct"] == t[gold],
                    "wrong interior counts",
                )
        else:
            baseline = (
                report["forms"]["original"] if key == "suffix" else report["native"]
            )
            c = baseline[ending]["cells"][side + str(rank)]
            check(
                c["correct"][j] == d["base"][gold]
                and c["mirror"][j] == d["base"][3 - gold],
                "wrong baseline",
            )
            if key != "suffix":
                views = (
                    report["views"][ending + str(rank)]
                    if key in ("flow", "reflow")
                    else report["ranks"][str(rank)]["views"][ending]
                )
                for arm, t in d.items():
                    check(
                        views["cells"][j][side][arm] == [t[gold], t[3 - gold]],
                        "wrong endpoint counts",
                    )


def audit(root, keys=CURRENT):
    previous = role.route_audit
    seen = set()
    for k in (
        *previous.earlier.PREVIOUS,
        *previous.earlier.CURRENT,
        *previous.CURRENT,
        *role.CURRENT,
    ):
        sets = {tuple(sorted(r["list"])) for r in experiment(k).rows()}
        check(
            len(sets) == (192 if k == "anchors" else 48) and not seen & sets,
            "old lists",
        )
        seen.update(sets)
    check(len(seen) == 2400, "unexpected history")
    result = {}
    total = 0
    for idx, k in enumerate(keys, 83):
        m = experiment(k)
        check(m.NAME == f"{k}-{idx}", "unexpected name")
        rows = m.rows()
        check_rows(rows, k)
        sets = previous.earlier.canonical(rows)
        check(not seen & sets, "lists leak")
        seen.update(sets)
        path = root / m.NAME
        rec = experiment(k + "_report").report(path)
        check(rec == preflight.read(path / "report.json"), "report mismatch")
        result[m.NAME] = {
            "lists": lab_plan.digest(sorted(sets)),
            "report": lab_plan.digest(rec),
            "rows": len(rows),
            "conditions": len(m.ARMS),
        }
        if k != "template":
            _, scores = gate.read_trials(path, m, rec["rules"])
            d = counts(rows, scores, k)
            crosscheck(d, rec, k)
            result[m.NAME]["positions"] = d
            total += len(rows) * len(m.ARMS)
    return {"disjoint_since_36": len(seen), "vectors": total, "trials": result}


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent), indent=2))
