"""Recompute every held-out report, quartet, answer label and layout balance."""

import importlib
import json
from collections import Counter
from itertools import permutations
from pathlib import Path

from experiments.cale import causal_compass as screen
from experiments.cale import lab_plan, preflight, route_audit
from experiments.cale.causal_stats import check

CURRENT = (
    "roleprobe",
    "compass",
    "rolemap",
    "rolecheck",
    "rankweight",
    "rankreplay",
    "anchors",
    "targetmap",
    "targetcheck",
)


def check_rows(rows, name):
    size = {"roleprobe": 8, "compass": 48}.get(name, 8)
    total = 192 if name == "anchors" else 48
    forms = (
        screen.FORMS
        if name == "compass"
        else (
            ("edge",)
            if name in ("anchors", "targetmap", "targetcheck")
            else ("original",)
        )
    )
    check(len(rows) == total * size, "items")
    groups = []
    for b in range(total):
        group = rows[b * size : (b + 1) * size]
        numbers = group[0]["list"]
        options = group[0]["options"]
        check(sorted(numbers) == sorted(options) and len(set(numbers)) == 4, "options")
        groups.append(tuple(numbers.index(n) for n in options))
        expected = {
            (style, form, left, k)
            for style in (0, 2)
            for form in forms
            for left in (False, True)
            for k in (1, 4)
        }
        if name == "roleprobe":
            observed = {(r["style"], r["k"]) for r in group}
            check(
                observed == {(s, k) for s in range(4) for k in (1, 4)}, "probe balance"
            )
        else:
            check(
                {(r["style"], r["form"], r["left"], r["k"]) for r in group} == expected,
                "factorial balance",
            )
        for r in group:
            k = r["k"]
            gold = numbers[k - 1 if r["left"] else -k]
            mirror = numbers[-k if r["left"] else k - 1]
            check(
                r["block"] == b
                and r["panel"] == b // 24
                and r["list"] == numbers
                and r["options"] == options,
                "list mismatch",
            )
            check(
                options[r["gold"]] == gold == r["matched"]
                and options[r["mirror"]] == mirror
                and r["slot"] == r["gold"]
                and "ABCD"[r["gold"]] == r["letter"],
                "wrong truthful label",
            )
            check(
                ("왼쪽" if r["left"] else "오른쪽") in r["question"]
                and f"{k}번째" in r["question"],
                "prompt",
            )
    check(
        all(
            Counter(groups[i : i + 24]) == Counter(permutations(range(4)))
            for i in range(0, total, 24)
        ),
        "order imbalance",
    )


def audit(root):
    previous = route_audit.earlier
    seen = set()
    checked = {}
    names = (*previous.PREVIOUS, *previous.CURRENT, *route_audit.CURRENT, *CURRENT)
    for i, key in enumerate(names, 36):
        module = importlib.import_module("experiments.cale.causal_" + key)
        check(module.NAME == f"{key}-{i}", "sequence")
        rows = module.rows()
        if key == "anchors":
            sets = set()
            for start in range(0, len(rows), 384):
                sets.update(previous.canonical(rows[start : start + 384]))
            check(len(sets) == 192, "reused confirmation list")
        else:
            sets = previous.canonical(rows)
        check(sets.isdisjoint(seen), "overlap")
        seen.update(sets)
        if key in CURRENT:
            check_rows(rows, key)
            path = root / module.NAME
            reader = importlib.import_module(
                "experiments.cale.causal_" + key + "_report"
            )
            report = reader.report(path)
            check(report == preflight.read(path / "report.json"), "report changed")
            checked[module.NAME] = {
                "lists": len(sets),
                "inputs": len(rows),
                "arms": len(module.ARMS),
                "list_digest": lab_plan.digest(sorted(sets)),
                "report_digest": lab_plan.digest(report),
            }
    return {"sets_since_36": len(seen), "checked": checked}


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent), indent=2))
