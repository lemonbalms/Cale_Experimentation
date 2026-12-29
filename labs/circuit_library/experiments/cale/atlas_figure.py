"""Render question pairs and the measured outcomes of each intervention locally."""

import json
import sys

from experiments.cale import atlas_report as report
from experiments.cale import preflight
from experiments.cale.causal_stats import check

p = report.p


def prompt(r):
    return {k: r[k] for k in ("question", "options", "letters")}


def payload(root):
    audit = report.main(root)
    check(
        audit == preflight.read(root / "atlas-report.json"),
        "audit mismatch",
    )
    rows, _ = report.data.load(root, "edit")
    entries = []
    for g, seeds in p.COHORTS.items():
        for s in seeds:
            source = p.generate(s)
            for k, record in enumerate(rows[s]):
                entries.append(
                    {
                        "group": g,
                        "seed": s,
                        "index": k,
                        "recipient": prompt(source[16 * k]),
                        "donor": prompt(source[16 * k + 12]),
                        "scores": record["scores"],
                        "number": 1 + k + 48 * seeds.index(s),
                    }
                )
    check(len(entries) == 192, "pairs")
    geometry = p.inputs()["calibration"]["geometry"]
    for j in range(3):
        obj = preflight.read(root / f"atlas-224/calib-{j}.json")
        for key, params in obj["vectors"].items():
            if key in geometry:
                geometry[key]["direct"] = params["norm"]
    return {"rows": entries, "decisions": audit["decisions"], "vectors": geometry}


def render(root):
    src = (root / "atlas_view.html.in").read_text()
    check(src.count("@@DATA@@") == 1, "placeholder")
    data = json.dumps(
        payload(root), ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return src.replace("@@DATA@@", data.replace("<", r"\u003c"))


if __name__ == "__main__":
    sys.stdout.write(render(p.ROOT))
