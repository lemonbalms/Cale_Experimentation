"""Explore cases where the sign of the two-row readout misses the joint logit."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_chervil as p
from experiments.cale.causal_stats import check


def contrasts(v):
    arm = v["arms"][0]

    def diff(name):
        return np.asarray(arm[name + "D"])[:, 1] - np.asarray(arm[name + "B"])[:, 1]

    signed = -np.sign(np.array(v["prediction"])[:, 0])
    return np.stack([signed, *(diff(k) for k in ("HH", "ZH", "cutA_H", "HZ"))], axis=1)


def counts(values):
    check(
        np.isfinite(values).all() and np.all(abs(values[:, 0]) == 1), "nonzero reader"
    )
    y = values[:, 0:1] * values[:, 1:]
    misses = y[y[:, 0] <= 0]
    return {
        "matched": (y[:, 0] > 0).sum().item(),
        "discrepancies": len(misses),
        "within_discrepancies": {
            k: {
                "agree": int((x > 0).sum()),
                "tie": int((x == 0).sum()),
                "opposite": int((x < 0).sum()),
            }
            for k, x in zip(("HH", "ZH", "cutA_H", "HZ"), misses.T, strict=True)
        },
    }


def report(root=p.ROOT):
    base = json.loads((root / "pivot-chervil.json").read_bytes())
    x = []
    for j in range(3):
        key = f"pivot-585/chervil-{j}.json"
        data = (root / key).read_bytes()
        check(hashlib.sha256(data).hexdigest() == base["hashes"][key], "score file")
        x.extend(contrasts(row) for row in json.loads(data)["rows"])
    out = counts(np.concatenate(x))
    check(
        out["matched"]
        == sum(
            v["reader"]["reader"]["logit"]
            for f in base["frames"].values()
            for v in f.values()
        ),
        "same endpoint",
    )
    return out


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True))
