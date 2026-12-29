"""Self-contained position-by-position comparison and 24th-layer rescue."""

import json

from experiments.cale import carry_data as data
from experiments.cale import carry_plan as p
from experiments.cale import carry_report as report
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check
from experiments.cale.tandem_figure import pack


def payload():
    audit = preflight.read(p.ROOT / "carry-audit.json")
    check(audit["rules"] == lab_plan.digest(p.RULES), "rules")
    obj = {
        "keys": data.keys(1),
        "modes": p.MODES,
        "arms": p.ARMS,
        "layouts": data.LAYOUTS,
        "groups": {},
    }
    for group, seeds in p.COHORTS.items():
        rows = [v for seed in seeds for v in p.generate(seed) if v["region"]]
        entry = {
            "rows": [
                [
                    v["id"],
                    v["list"],
                    v["letters"],
                    v["options"],
                    v["prompt_gold"],
                    v["mirror"],
                    v["gold"],
                    v["suffix"],
                ]
                for v in rows
            ]
        }
        for mode in p.MODES:
            x, y, refs = data.gather(group, mode)
            rec = audit["groups"][group]["modes"][mode]
            check(rec["refs"] == refs, "results changed")
            for layout in data.LAYOUTS:
                stats, _ = report.metrics(x, y, layout)
                check(
                    all(rec["layouts"][layout][k] == v for k, v in stats.items()),
                    "count mismatch",
                )
            entry[mode] = pack([x[k] for k in data.keys(1)])
        obj["groups"][group] = entry
    return obj


if __name__ == "__main__":
    src = (p.ROOT / "carry_view.html.in").read_text()
    content = json.dumps(
        payload(), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    (p.ROOT / "carry.html").write_text(
        src.replace("__DATA__", content.replace("<", "\\u003c"))
    )
