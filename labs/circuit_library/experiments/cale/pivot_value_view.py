"""Build the offline comparison from verified raw score shards, with no model data."""

import hashlib
import json

from experiments.cale import (
    lab_plan,
    pivot_figure,
    pivot_rank,
    pivot_value,
    pivot_vcontrol,
    preflight,
)
from experiments.cale import pivot_relay_report as rr
from experiments.cale.causal_stats import check

ROOT = pivot_value.p.ROOT
STUDIES = (pivot_value, pivot_vcontrol, pivot_rank)


def scores(study, root=ROOT):
    k = study.key
    summary = preflight.read(root / f"pivot-{k}.json")
    check(summary["plan"] == lab_plan.digest(study.PLAN), "plan")
    ordered = [None] * 384
    for job in range(3):
        path = f"pivot-{study.GROUPS[0]}/{k}-{job}.json"
        raw = preflight.read(root / path)
        check(
            hashlib.sha256((root / path).read_bytes()).hexdigest()
            == summary["hashes"][path],
            "raw digest",
        )
        check(all(raw[n] == v for n, v in study.metadata(job).items()), "wrong inputs")
        ordered[job::3] = raw["scores"]
    panels = {}
    for i, group in enumerate(study.GROUPS):
        cohort = summary["cohorts"][group]
        words = study.panels()[i]
        data = {}
        for j, l in enumerate("AB"):
            records = ordered[(2 * i + j) * 96 : (2 * i + j + 1) * 96]
            x = rr.decode(words, records, study.ARMS, study.REPLAYS)
            check(rr.summarize(x) == cohort["scores"][l], "choice mismatch")
            data[l] = []
            for t in (0, 1):
                trials = []
                for rec, word in zip(records, words, strict=True):
                    row = []
                    for arm in range(32):
                        pos = 2 * arm + t
                        best, other = pivot_figure.decision(rec, word, t, pos)
                        original = pivot_figure.decision(rec, word, 1 - t, pos)[1]
                        row.append([best, original, other])
                    trials.append(row)
                data[l].append(trials)
        panels[group] = {
            "words": words,
            "arms": study.ARMS,
            "trials": data,
            "replicated": summary["replicated"],
            "native": {l: cohort["gate"][l]["pass"] for l in "AB"},
        }
    return panels


def build(root=ROOT):
    all_panels = {}
    for module in STUDIES:
        all_panels.update(scores(module.Study(), root))
    check(len(all_panels) == 6, "missing panels")
    obj = json.dumps(
        all_panels, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    check("<" not in obj, "unsafe label")
    return (root / "pivot-value.html.in").read_text().replace("@@DATA@@", obj)


if __name__ == "__main__":
    print(build(), end="")
