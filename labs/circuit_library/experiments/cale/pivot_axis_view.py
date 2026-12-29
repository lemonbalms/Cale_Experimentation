"""Build an offline view of every role, cue and matched control with exact winners."""

import json

from experiments.cale import pivot_axis_report as r
from experiments.cale import pivot_locus as p
from experiments.cale import pivot_locus_report as s
from experiments.cale.causal_stats import check

ROOT = p.ROOT


def collect(root=ROOT):
    data = {}
    for study, key, width in ((p.prior, "axis", 3), (p, "locus", 4)):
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
            x = r.decode(pairs, [v["scores"] for v in slices])
            panel = saved["cohorts"][tag]
            check(r.summarized(x, arms) == panel["scores"], "summary drift")
            audit = r.geometry(slices)[1] if width == 3 else s.geometry(slices)
            check(
                audit == panel["controls" if width == 3 else "geometry"], "dose drift"
            )
            data[tag] = {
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
    template = (ROOT / "pivot-axis.html.in").read_text()
    return template.replace("@@DATA@@", json.dumps(collect(), separators=(",", ":")))


if __name__ == "__main__":
    print(build(), end="")
