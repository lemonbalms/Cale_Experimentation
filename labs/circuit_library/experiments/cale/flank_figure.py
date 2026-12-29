"""Generate a self-contained four-way viewer directly from the evidence."""

import json

from experiments.cale import flank_data as data
from experiments.cale import flank_plan as p
from experiments.cale import lab_plan, preflight
from experiments.cale import tandem_report as t
from experiments.cale.causal_stats import check
from experiments.cale.tandem_figure import pack

ORDER = [t.lookup(d, u, l) for l in t.LAYOUTS for d in p.MASKS for u in p.SITES]


def payload():
    audit = preflight.read(p.ROOT / "flank-audit.json")
    check(audit["criteria"] == lab_plan.digest(p.RULES), "different plan")
    exposure = preflight.read(p.ROOT / "flank-exposure.json")
    groups = {}
    for group, seeds in p.COHORTS.items():
        rows = [r for seed in seeds for r in p.generate(seed)]
        doc = audit["groups"][group]
        entry = {
            "layers": {},
            "rows": [
                [
                    r["id"],
                    r["list"],
                    r["letters"],
                    r["options"],
                    r["prompt_gold"],
                    r["question"].splitlines()[1],
                ]
                for r in rows
            ],
        }
        groups[group] = entry
        for cut in p.LAYERS:
            x, y, gaps, refs = data.gather(group, cut)
            rec = doc["cuts"][str(cut)]
            check(
                rec["refs"] == refs and rec["gap"] == data.diagnostics(x, y, gaps),
                "changed result",
            )
            checked = exposure["groups"][group]
            check(
                checked["refs"][str(cut)] == [a["digest"] for a in refs],
                "secondary sources",
            )
            if cut == 19:
                entry["base"] = pack([x["base"]])
            entry["layers"][cut] = {
                "flips": {
                    l: {
                        k: checked["layouts"][l]["switch"][k]["values"][
                            p.LAYERS.index(cut)
                        ]
                        for k in p.SITES
                    }
                    for l in t.LAYOUTS
                },
                "scores": pack([x[k] for k in ORDER]),
                "gaps": {site:gaps[...,j,0].ravel().tolist() for j,site in enumerate(p.SITES)},
                "tests": {
                    l: {
                        m: {
                            key: v[str(cut)]["pass"]
                            for key, v in doc["tests"][l][m]["sides"].items()
                        }
                        for m in t.METRICS
                    }
                    for l in t.LAYOUTS
                },
            }
    return {"groups": groups, "layouts": t.LAYOUTS, "cuts": p.LAYERS, "keys": ORDER}


if __name__ == "__main__":
    template = (p.ROOT / "flank_view.html.in").read_text()
    content = json.dumps(
        payload(), allow_nan=False, ensure_ascii=False, separators=(",", ":")
    )
    (p.ROOT / "flank.html").write_text(
        template.replace("__DATA__", content.replace("<", "\\u003c"))
    )
