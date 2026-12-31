"""Read the letter code before and after the same site's insertion and rescue.

Descriptive complement to the frozen tests. A four-prompt interaction is counted
once, not once per prompt. Letter-score paths are not probabilities.
"""

from itertools import product

import numpy as np

from experiments.cale import pivot_phrasing as p
from experiments.cale import pivot_strait_report as core
from experiments.cale.causal_stats import check


def split(a, b, c, d):
    out = np.stack((a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d)) / 4
    m, q, l, x = out
    for left, right in zip(
        (a, b, c, d),
        (m + q + l + x, m - q + l - x, m + q - l - x, m - q - l + x),
        strict=True,
    ):
        check(np.allclose(left, right, atol=1e-9, rtol=0), "four-state reconstruction")
    return out


def read(x, target, rival):
    check(x.shape == (len(target), 26) and (target != rival).all(), "letter labels")
    hi = x[np.arange(len(x)), target, None]
    lo = x[np.arange(len(x)), rival, None]
    expected = ((x >= hi).sum(1) == 1) & ((x <= lo).sum(1) == 1)
    reverse = ((x <= hi).sum(1) == 1) & ((x >= lo).sum(1) == 1)
    return expected, reverse, (hi - lo)[:, 0]


def quartet(jobs, part, i):
    check(i % 2 == 0, "count once")
    scores = {
        (q, z): core.interleave([r[i + q]["signals"] for r in jobs], z)
        for q, z in product((0, 1), repeat=2)
    }
    m, q, l, d = split(scores[0, 0], scores[1, 0], scores[0, 1], scores[1, 1])
    letters = np.array(
        [[ord(word[0]) - 65 for word in words] for words in part.words(i)]
    )
    result = {}
    for j, name in enumerate(p.CONDITIONS):
        ok, rev, s = read(d[:, j], *letters.T)
        if name == "base":
            native = ok
        if name == "swap":
            lost = native & ~ok
        result[name] = {
            "correct": int(ok.sum()),
            "reverse": int(rev.sum()),
            "total": len(ok),
            "lost": int((native & ~ok).sum()),
            "gained": int((~native & ok).sum()),
            "d": float(s.sum()),
        }
        for key, values in (("m", m), ("q", q), ("l", l)):
            good, _, contrast = read(values[:, j], *letters.T)
            result[name][key] = float(contrast.sum())
            result[name][key + "Correct"] = int(good.sum())
        if name.startswith("back_"):
            result[name].update(
                recovered=int((lost & ok).sum()),
                newLoss=int((native & ~lost & ~ok).sum()),
            )
    return result


def combine(cells):
    check(len(cells) == 2, "one quartet per block")
    out = {key: core.add_fields([c[key] for c in cells]) for key in p.CONDITIONS}
    for key, row in out.items():
        check(
            row["total"] == 192 and row["correct"] + row["reverse"] <= 192,
            "decoding count",
        )
        for field in "mqld":
            row[field] /= row["total"]
        if key.startswith("back_"):
            check(
                row["lost"] == out["swap"]["lost"] - row["recovered"] + row["newLoss"],
                "restoration identity",
            )
    return out
