"""Grade the untouched five-letter pilot before starting confirmation."""

import json

import numpy as np

from experiments.cale import pivot_axis_report as base
from experiments.cale import pivot_dispatch as p
from experiments.cale.causal_stats import check


def eligibility(root=p.ROOT):
    hashes = {}
    pilot = base.raw.read(root / "pivot-354check/eligibility.json", hashes)
    words = [w for four in p.PLAN["panels"][0] for w in four]
    check(
        pilot["words"] == words
        and pilot["meta"] == p.frozen()
        and len(pilot["scores"]) == 2,
        "pilot identity",
    )
    for record in pilot["scores"]:
        base.validate(record)

    def field(k):
        return np.concatenate([b[k] for b in pilot["scores"]])

    labels = np.array([ord(w[-1]) - 33 for w in words])
    ids = field("top")[:, 0]
    gap = (
        field("letters")[np.arange(len(words)), labels - 32]
        - field("values")[np.arange(len(words)), (ids == labels).astype(int)]
    )
    counts = (gap > 0).reshape(4, 32).sum(1)
    means = gap.reshape(4, 32).mean(1)
    return {
        "hashes": hashes,
        "correct": int(counts.sum()),
        "counts": counts.tolist(),
        "mean_gap": means.tolist(),
        "ties": int((gap == 0).sum()),
        "pass": bool(counts.sum() >= 112 and means.min() > 0),
    }


if __name__ == "__main__":
    print(json.dumps(eligibility(), indent=2))
