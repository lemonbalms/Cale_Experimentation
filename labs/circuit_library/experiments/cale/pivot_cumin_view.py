"""Bundle only per-panel aggregates for the offline expert and correction explorer."""

import json

from experiments.cale import pivot_cumin as p
from experiments.cale.causal_stats import check


def build(report, root=p.ROOT):
    check(
        report["spec"] == json.loads((root / "pivot-cumin-inputs.json").read_bytes())
        and report["tails"] == p.TAILS
        and len(report["frames"]) == 16,
        "frozen design",
    )
    bank = {}
    for tag, row in report["frames"].items():
        panel, cue, w = tag.split(".")
        pair = panel[:2] + "." + cue
        combined = report["words"][pair]
        panels = report["panels"][pair + "." + w]
        trial = report["trials"][tag]

        def compact(v, panel=panel):
            return {
                c: [v[c][s] for s in ("target", "partner", "gap", "strict")]
                for c in panel[:2]
            }

        stats = {}
        for i, label in enumerate(trial["labels"]):
            if label.endswith(".margin"):
                continue
            stats[label] = [
                trial["mean"][i],
                *[a[i] for a in trial["interval"]],
                trial["verdict"][label],
                panels[label],
                combined[label],
            ]
        bank[tag] = {
            "stats": stats,
            "cube": {
                k: {x: compact(v) for x, v in arm.items() if x in p.CUBE}
                for k, arm in row["cube"].items()
            },
            "signal": row["signal"],
            "accuracy": row["accuracy"],
            "gates": row["gates"],
            "eligible": row["baseline"]["eligible"],
        }
    template = (root / "pivot-cumin.html.in").read_text()
    check(template.count("__DATA__") == 1, "payload")
    return template.replace(
        "__DATA__",
        json.dumps(bank, allow_nan=False, separators=(",", ":")).replace(
            "<", "\\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(json.loads((p.ROOT / "pivot-cumin.json").read_bytes())), end="")
