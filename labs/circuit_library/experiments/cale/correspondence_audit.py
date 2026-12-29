"""Verify held-out list identities against the earlier choice experiments."""

import importlib
import json
from collections import Counter
from itertools import permutations
from pathlib import Path

from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

PREVIOUS = [
    "basis",
    "project",
    "erase",
    "readout",
    "column",
    "address",
    "pathway",
    "lag",
    "offset",
    "recenter",
    "serial",
    "mirror",
    "wordparts",
    "segment",
    "phrase",
    "particle",
    "seam",
    "partition",
    "depend",
    "depthscan",
    "linepath",
    "conduit",
    "junction",
    "headmap",
    "bundle",
    "headsite",
    "within",
    "projected",
]
CURRENT = ("align", "align21", "referent")


def canonical(rows):
    groups = {tuple(sorted(r["list"])) for r in rows}
    check(
        len(groups) == 48 and all(len(set(g)) == len(g) == 4 for g in groups),
        "invalid lists",
    )
    return groups


def check_layout(rows):
    expected = Counter(permutations(range(4)))
    for panel in (0, 1):
        for style in range(4):
            for layout in range(4):
                sel = (
                    r
                    for r in rows
                    if (r["panel"], r["style"], r["layout"]) == (panel, style, layout)
                )
                orders = Counter(
                    tuple(r["list"].index(n) for n in r["options"]) for r in sel
                )
                check(orders == expected, "unbalanced option order")


def audit(root):
    registry = {}
    counts = {}
    for number, key in enumerate([*PREVIOUS, *CURRENT], 36):
        m = importlib.import_module(f"experiments.cale.causal_{key}")
        check(m.NAME == f"{key}-{number}", "wrong experiment")
        rows = m.rows()
        groups = canonical(rows)
        check(not groups.intersection(registry), "overlap including reordered lists")
        registry.update(dict.fromkeys(groups, m.NAME))
        if key not in CURRENT:
            continue
        check_layout(rows)
        reader = importlib.import_module(f"experiments.cale.causal_{key}_report")
        out = root / m.NAME
        check(reader.report(out) == preflight.read(out / "report.json"), "report drift")
        counts[m.NAME] = {
            "unique_sets": len(groups),
            "rows": len(rows),
            "receivers": sum(r["layout"] < 4 for r in rows),
            "list_digest": lab_plan.digest(sorted(groups)),
            "report_digest": lab_plan.digest(preflight.read(out / "report.json")),
        }
    return {"unique_sets_since_36": len(registry), "checked": counts}


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent), indent=2))
