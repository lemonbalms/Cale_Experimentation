"""Build an offline view of every role, cue and matched control with exact winners."""

import json

from experiments.cale import pivot_axis_report as r
from experiments.cale import pivot_stride as p
from experiments.cale import pivot_stride_report as s
from experiments.cale.causal_stats import check

ROOT = p.ROOT


def collect(root=ROOT):
    data = {}
    for key, width in (("stride", 4), ("reread", 2)):
        study = p.Study(key)
        rows, hashes, _, fit, _ = r.read(root, study=study, key=key, width=width)
        saved = p.preflight.read(root / f"pivot-{key}.json")
        check(
            hashes == saved["hashes"]
            and fit == saved["fit"]
            and saved["plan"] == study.frozen()["plan"],
            "unverified source",
        )
        arms = (*study.ARMS, "natural")
        for i, (tag, pairs) in enumerate(
            zip(study.GROUPS, study.samples()[1:], strict=True)
        ):
            slices = rows[96 * i : 96 * (i + 1)]
            x, gates, geometry, _, damage = s.analyze(study, pairs, slices, fit)
            panel = saved["cohorts"][tag]
            summary = r.summarized(
                {k: v for k, v in x.items() if k not in ("pair", "loss")}, arms
            )
            check(
                summary == panel["scores"]
                and gates == panel["gate"]
                and geometry == panel["geometry"]
                and damage == panel["recovery"],
                "summary drift",
            )
            data[tag] = {
                "margin": x["pair"].round(5).tolist(),
                "pairs": pairs,
                "arms": arms,
                "verdict": panel["verdict"],
                "top": [
                    [
                        v[0] if v[0] != v[1] and a > b else None
                        for v, (a, b) in zip(
                            item["scores"]["top"], item["scores"]["values"], strict=True
                        )
                    ]
                    for item in slices
                ],
                **{k: x[k + "_gap"].round(5).tolist() for k in ("own", "donor")},
            }
    return data


def build():
    template = (ROOT / "pivot-stride.html.in").read_text()
    return template.replace("@@DATA@@", json.dumps(collect(), separators=(",", ":")))


if __name__ == "__main__":
    print(build(), end="")
