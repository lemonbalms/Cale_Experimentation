"""Verify independent lists and balanced permutations in the intervention series."""

import importlib
import json
from collections import Counter
from itertools import permutations
from pathlib import Path

from experiments.cale import correspondence_audit as earlier
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

CURRENT = (
    "contrast",
    "routes",
    "combined",
    "necessity",
    "terminal",
    "repeat",
    "boundary",
)


def balanced(rows):
    check(
        len(rows) == 192 and [r["style"] for r in rows] == list(range(4)) * 48,
        "quartets",
    )
    for i in range(0, len(rows), 4):
        q = rows[i : i + 4]
        check(
            all(
                r["block"] == i // 4
                and r["panel"] == i // 96
                and r["list"] == q[0]["list"]
                and r["options"] == q[0]["options"]
                and r["options"][r["mirror"]] == r["list"][0]
                and r["options"][r["gold"]] == r["list"][-1]
                for r in q
            ),
            "unmatched endpoints",
        )
    for j in (0, 96):
        orders = Counter(
            tuple(r["list"].index(v) for v in r["options"])
            for r in rows[j : j + 96 : 4]
        )
        check(orders == Counter(permutations(range(4))), "imbalanced")


def audit(root):
    seen = set()
    records = {}
    for i, name in enumerate([*earlier.PREVIOUS, *earlier.CURRENT, *CURRENT], 36):
        m = importlib.import_module(f"experiments.cale.causal_{name}")
        check(m.NAME == f"{name}-{i}", "sequence")
        rows = m.rows()
        keys = earlier.canonical(rows)
        check(seen.isdisjoint(keys), "reused numbers")
        seen.update(keys)
        if name in CURRENT:
            balanced(rows)
            out = root / m.NAME
            reader = importlib.import_module(f"experiments.cale.causal_{name}_report")
            report = reader.report(out)
            check(report == preflight.read(out / "report.json"), "stale report")
            records[m.NAME] = {
                "unique_sets": len(keys),
                "inputs": len(rows),
                "conditions": len(m.ARMS),
                "list_digest": lab_plan.digest(sorted(keys)),
                "report_digest": lab_plan.digest(report),
            }
    return {"unique_sets_since_36": len(seen), "checked": records}


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent), indent=2))
