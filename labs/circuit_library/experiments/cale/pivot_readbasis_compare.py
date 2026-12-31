"""Create an offline, aggregate-only explorer of the two independent experiments."""

import json
from pathlib import Path

from experiments.cale import pivot_lagflow_view as lag
from experiments.cale import pivot_readbasis_view as basis

ROOT = Path(__file__).resolve().parent


def compact(a, b):
    flows = []
    for name, row in lag.pairs(a):
        for key in lag.WAYS:
            for goal in ("natural", "row"):
                summary = row[key][goal]
                grid = []
                for k in [*(f"m{j}" for j in range(16)), "lag", "turn", "key", "value"]:
                    t = summary["routes"][k]
                    effects = [
                        row["metrics"][m][key][goal]["scores"][k]["value"]
                        for m in ("near", "far")
                    ]
                    grid.append([*effects, t["matched"], t["added"], t["ties"]])
                flows.append([name, summary["target"]["moves"], grid])
    panels = []
    for lang, start in basis.GROUPS:
        for row in b["rows"][start : start + 3]:
            metrics = []
            for rival in ("A-gold", "A-ref"):
                z = row["metrics"][rival]
                metrics.append(
                    [
                        z["forward"][k]["value"]
                        for k in (
                            "mean.p2.1",
                            "meanrot.1",
                            "project.1",
                            "perp.1",
                            "swapdelta.1",
                        )
                    ]
                )
            choice = row["choices"]
            selected = [
                choice[k]["lostA"]
                for k in (
                    "m63",
                    "rest.p2.1",
                    "drop.p2.1",
                    "remove.p2.1",
                    "removeproj.1",
                )
            ]
            panels.append([row["fraction"], row["meanR"], metrics, selected])
    return [flows, panels]


def render(a, b, tpl):
    clean = json.dumps(
        compact(a, b), allow_nan=False, ensure_ascii=False, separators=(",", ":")
    )
    if "<" in clean or tpl.count("__MEASURED__") != 1:
        raise ValueError("template")
    return tpl.replace("__MEASURED__", clean)


def main(root):
    a, b = (
        json.loads((root / f"pivot-{name}.json").read_bytes())
        for name in ("lagflow", "readbasis")
    )
    path = root / "pivot-readbasis-compare.html"
    path.write_text(render(a, b, path.with_suffix(".html.in").read_text()))


if __name__ == "__main__":
    main(ROOT)
