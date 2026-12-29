"""Build an offline view of every role, cue and matched control with exact winners."""

import json

import numpy as np

from experiments.cale import pivot_conduit as p
from experiments.cale import pivot_conduit_report as r
from experiments.cale.causal_stats import check

ROOT = p.ROOT


def collect(root=ROOT):
    data = {}
    for key in ("conduit", "columns", "aligned"):
        study, rows, hashes, weights, fit, _ = r.read(root, key)
        saved = p.preflight.read(root / f"pivot-{key}.json")
        check(
            hashes == saved["hashes"]
            and fit == saved["fit"]
            and weights == saved["layers"]
            and saved["plan"] == study.frozen()["plan"],
            "unverified source",
        )
        arms = (*study.ARMS, "natural")
        for i, (tag, pairs) in enumerate(
            zip(study.GROUPS, study.samples()[1:], strict=True)
        ):
            slices = rows[96 * i : 96 * (i + 1)]
            x, details = r.analyze(study, pairs, slices, fit)
            panel = saved["cohorts"][tag]
            check(all(v == panel[k] for k, v in details.items()), "summary drift")
            a = np.array([row["path"] for row in slices])
            share = a / a.sum(axis=-1, keepdims=True)
            data[tag] = {
                "margin": x["pair"].round(5).tolist(),
                "pairs": pairs,
                "arms": arms,
                "heads": r.selection(fit),
                "share": (1e5 * share).round().astype(int).tolist(),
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
    template = (ROOT / "pivot-conduit.html.in").read_text()
    return template.replace("@@DATA@@", json.dumps(collect(), separators=(",", ":")))


if __name__ == "__main__":
    print(build(), end="")
