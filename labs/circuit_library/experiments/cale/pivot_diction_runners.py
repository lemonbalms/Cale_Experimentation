"""Post hoc check for selection of different runner tokens across wordings.

Reuses only the measured, pre-edit second token. No new hypothesis tests.
"""

import json
from itertools import product

import numpy as np

from experiments.cale import full
from experiments.cale import pivot_diction as p
from experiments.cale import pivot_diction_report as r
from experiments.cale import pivot_diction_verify as verify
from experiments.cale.causal_stats import check

CATEGORIES = ("shared", "distinct", "ties")
LABELS = (
    "list",
    "sequence",
    "home",
    "full",
    "shift",
    "latePut",
    "lateBack",
    "damage",
    "lateRepair",
)
COLS = (
    "pairs",
    "endpointRunner",
    *(
        f"{out}.{k}"
        for out in (
            "end",
            "runner",
            "target",
            "opposite",
            "second",
            "secondMinusOpposite",
        )
        for k in LABELS
    ),
)


def partition(y, tied, ids):
    """Only unique wins in both wordings. Flag a tie in either runner slot."""
    ok = r.unique(y).all(0)
    ambiguous = tied.any(0)
    same = y[0, :, 3] == y[1, :, 3]
    endpoint = (y[:, :, 3] == ids).all(0)
    masks = np.stack([ok & same & ~ambiguous, ok & ~same & ~ambiguous, ok & ambiguous])
    check(np.array_equal(masks.sum(0), ok.astype(int)), "partition")
    check(not (endpoint & ~same).any(), "constant rival")
    return masks, endpoint


def values(gaps):
    """Per-pair quantities, averaged over directions for damage and rescue."""
    a, b = [r.expand(x)["lead"] for x in gaps]
    f = a - b
    put = f[0] - f[p.MASKS.index("late")]
    back = f[p.MASKS.index("except.late")] - f[15]
    loss = (gaps[:, 0] - gaps[:, r.SWAP]).mean(0)
    repair = (gaps[:, r.BACK["late"]] - gaps[:, r.SWAP]).mean(0)
    return np.stack(
        (a[0], b[0], f[0], f[15], f[0] - f[15], put, back, loss, repair), axis=1
    )


def decompose(target, opposite, second):
    """Separate token scores. A common logit offset cancels in both gaps."""
    raw = [values(x) for x in (target, opposite, second)]
    gaps = [values(target - opposite), values(target - second)]
    contrast = values(second - opposite)
    check(
        np.allclose(raw[0] - raw[1], gaps[0], rtol=0, atol=1e-9)
        and np.allclose(raw[0] - raw[2], gaps[1], rtol=0, atol=1e-9)
        and np.allclose(gaps[0] - gaps[1], contrast, rtol=0, atol=1e-9),
        "three-token closure",
    )
    return (*gaps, *raw, contrast)


def aggregate(jobs, j, doc):
    part = p.Shard(j)
    sums = np.zeros((3, 192, len(COLS)))
    for b, c, q, z in product((0, 1), (0, 2), (0, 1), (0, 1)):
        i = b * 12 + c * 4 + q
        ix = (i, i + 2)
        y = np.stack(
            [
                r.join(jobs, k, z, lambda row: [row["live"][name] for name in p.NAMES])
                for k in ix
            ]
        )
        frozen = np.stack(
            [r.join(jobs, k, z, lambda row: row["liveRunner"]) for k in ix]
        )
        tied = np.array(
            [
                [jobs[h % 3][k]["liveTied"][2 * (h // 3) + z] for h in range(96)]
                for k in ix
            ]
        )
        ids = np.array([ord(v[z]) - 33 for v in part.rival(i)])
        masks, endpoint = partition(y[:, 0], tied, ids)
        entry = doc["rows"][j * 12 + b * 6 + c * 2 + q]["orders"][z]
        check(int(masks.sum()) == entry["common"], "common win count")
        cols = decompose(y[:, :, :, 0], y[:, :, :, 1], frozen)
        check(np.array_equal(cols[0][endpoint], cols[1][endpoint]), "same ID")
        x = np.column_stack((np.ones(96), endpoint, *cols))
        sums[:, 96 * b : 96 * (b + 1)] += masks[:, :, None] * x
    return sums


def estimate(x, counts):
    # Resample stems, retaining every matching observation, then form the ratio.
    check(x.shape == (192, len(COLS)) and np.isfinite(x).all(), "matrix")
    n = x[:, 0].sum()
    check(n > 0, "no observed pairs")
    boot = counts @ x
    valid = boot[:, 0] > 0
    boot = boot[valid, 2:] / boot[valid, :1]
    check(len(boot) > 0, "empty draws")
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    ci = np.stack((lo, x[:, 2:].sum(0) / n, hi), 1)
    return {
        "pairs": int(n),
        "stems": int((x[:, 0] > 0).sum()),
        "endpointRunner": int(x[:, 1].sum()),
        "draws": len(boot),
        "ci": dict(zip(COLS[2:], ci.tolist(), strict=True)),
    }


def run(root=p.ROOT):
    doc = json.loads((root / "pivot-diction.json").read_bytes())
    parts = []
    for j in range(2):
        jobs, meta, _ = verify.load(j, root)
        check(doc["sources"][j] == meta, "score provenance")
        parts.append(aggregate(jobs, j, doc))
        del jobs
    weights = np.rint(r.core.draws(p) * 192)
    table = {}
    for name, x in (("first", parts[0]), ("second", parts[1]), ("both", sum(parts))):
        group = {k: estimate(v, weights) for k, v in zip(CATEGORIES, x, strict=True)}
        group["all"] = estimate(x.sum(0), weights)
        table[name] = group
    primary = doc["primary"]
    allpairs = table["both"]["all"]
    check(allpairs["pairs"] == primary["common"], "original coverage")
    for term, field in (
        ("home", "home"),
        ("shift", "shift"),
        ("latePut", "late.put"),
        ("lateBack", "late.back"),
    ):
        check(
            abs(
                allpairs["ci"]["runner." + term][1]
                - primary["runner.lead"]["conditional"][field]
            )
            < 1e-8,
            "runner mean",
        )
    return {"sources": doc["sources"], "postHoc": True, "contexts": table}


if __name__ == "__main__":
    out = r.core.old.stable(run())
    full.atomic(
        p.ROOT / "pivot-diction-runners.json",
        json.dumps(out, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n",
    )
    print(
        "common original wins",
        [(k, v["pairs"]) for k, v in out["contexts"]["both"].items()],
    )
