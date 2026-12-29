"""Decode signed changes without consulting the options. Exploratory after the first cohort."""

import json

import numpy as np

from experiments.cale import contrast_space
from experiments.cale import legend_plan as m
from experiments.cale import legend_report as r
from experiments.cale.causal_stats import check

PAIRS = np.array([(a, b) for a in range(4) for b in range(4) if a != b])


def cosine(x, c):
    delta = c[PAIRS[:, 1]] - c[PAIRS[:, 0]]
    axes = delta / np.linalg.norm(delta, axis=1, keepdims=True)
    return (x @ axes.T) / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def decode(scores):
    winner = scores.argmax(-1)
    return np.where(
        ((scores == scores.max(-1, keepdims=True)).sum(-1) == 1)[:, None],
        PAIRS[winner],
        -1,
    )


def analyze(root, seed):
    rows, logits, info, _ = r.read(root, seed)
    train = root / "contrast-183"
    check(contrast_space.sha(train / "basis.npz") == r.z.w.selection.BASIS, "basis")
    a = contrast_space.load_basis(train)
    centers = {k: a[k + "_centers"] @ a[k].T for k in ("r", "v")}
    y = r.b.keys(rows)[0].ravel()
    b = r.b.common.winner(logits["base"]).ravel()
    results = {}
    for donor, mask in r.z.DONORS.items():
        if donor not in r.z.FLIP:
            continue
        x = info[donor]
        comparisons = {k: cosine(x[k], centers[k]) for k in centers}
        comparisons["both"] = comparisons["r"] + comparisons["v"]
        item = {}
        for k, v in comparisons.items():
            predicted = decode(v)
            index = np.arange(len(y)) ^ mask
            hit = np.all(predicted == np.stack([y, y[index]], axis=1), axis=1)
            native = np.all(predicted == np.stack([b, b[index]], axis=1), axis=1)
            actual = r.b.common.winner(logits[donor + "_" + k]).ravel()
            outcome = np.all(predicted == np.stack([b, actual], axis=1), axis=1)
            item[k] = {
                "behavior_pair": int(hit.sum()),
                "native_pair": int(native.sum()),
                "edited_pair": int(outcome.sum()),
                "per_cell_min": int(hit.reshape(r.SHAPE).sum(0).min()),
                "ties": int((predicted[:, 0] < 0).sum()),
            }
        results[donor] = item
    return results


if __name__ == "__main__":
    print(json.dumps({str(s): analyze(m.ROOT, s) for s in m.HELD}, indent=2))
