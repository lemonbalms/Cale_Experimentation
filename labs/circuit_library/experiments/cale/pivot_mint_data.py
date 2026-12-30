"""Validate the frozen inputs, interventions, output controls and complete raw rows."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_mint as p
from experiments.cale import pivot_pine_data as pine
from experiments.cale.causal_stats import check

TOKENS = [
    "952d4d69488ae8732052b813ae33e516b61cc88501f377518f67532a9fb02c37",
    "af2df1ba6a6aba62036852a17ca8362f04c31d5d44b3cdb8e6f4ad623433cfa6",
    "f6ef1d5f78f0150d9ead46eecd00103dcfeda64065357d3112d9b1635a3dda33",
]
GEOMETRY = (*p.SITES, "matrix")


def geometry(grams):
    g = np.asarray(grams, float).reshape(-1, 3, 3)
    scale = np.max(abs(g), axis=(1, 2), keepdims=True).clip(min=1)
    check(
        np.isfinite(g).all()
        and np.allclose(g, g.transpose(0, 2, 1), atol=1e-12, rtol=1e-12)
        and np.linalg.eigvalsh(g / scale).min() >= -1e-10,
        "real Gram matrix",
    )
    norms = np.sqrt(np.diagonal(g, axis1=1, axis2=2))
    if not (norms > 0).all():
        return {"matched": False, "zero": True}
    ratios = norms[:, 1:] / norms[:, :1]
    cos = abs(g[:, 0, 1:]) / (norms[:, 1:] * norms[:, :1])
    lo, hi, peak = float(ratios.min()), float(ratios.max()), float(cos.max())
    return {
        "low": lo,
        "high": hi,
        "cos": peak,
        "matched": lo >= 0.95 and hi <= 1.05 and peak <= 0.05,
    }


def validate(row, first):
    check(
        set(row) == {"geometry", "scores", "calls", "signals", "screen"}
        and set(row["geometry"]) == set(GEOMETRY)
        and set(row["scores"]) == set(row["signals"]) == set(p.MODES),
        "inventory",
    )
    check(
        len(row["calls"]) == 37
        and all(a in (1, 64) and b == 0 or (a, b) == (0, 1) for a, b in row["calls"]),
        "routed checks",
    )
    for a in row["geometry"].values():
        pine.numbers(a, (2, 2, 3, 3))
    for result in row["scores"].values():
        check(set(result) == set(p.ROUTES), "all readouts")
        pine.check_scores(list(result.values()), first)
    ref = row["scores"]["ref"]
    check(
        ref["live"] == ref["local"] and ref["P"] == ref["T"] == ref["PT"],
        "native readouts",
    )
    z = pine.numbers([row["signals"][k] for k in p.MODES], (len(p.MODES), 32, 2, 3))
    norm, dot, move = np.moveaxis(z, 3, 0)
    check(
        (norm >= 0).all()
        and (move >= 0).all()
        and (norm == norm[0]).all()
        and not move[0].any()
        and (dot**2 <= norm * move * (1 + 1e-10) + 1e-9).all(),
        "valid transfer",
    )
    check(set(row["screen"]) == {"36", "38"}, "two screens")
    for raw in row["screen"].values():
        a = pine.numbers(raw, (2, 32, 34))
        check(
            np.allclose(a[:, :, 0].T, norm[0], rtol=1e-9, atol=1e-8),
            "paired signal energy",
        )


def load(root):
    hashes = {}

    def read(file):
        buf = (root / file).read_bytes()
        hashes[file] = hashlib.sha256(buf).hexdigest()
        return json.loads(buf)

    ref = read("pivot-lattice.json")
    spec = read("pivot-mint-inputs.json")
    check(hashes["pivot-lattice.json"] == p.PRIOR and p.spec() == spec, "fixed study")
    jobs = []
    for j in range(3):
        base = f"pivot-406/lattice-{j}.json"
        old = read(base)
        item = read(f"pivot-553/mint-{j}.json")
        check(
            hashes[base] == ref["hashes"][base]
            and item["job"] == j
            and item["tokens"] == TOKENS[j]
            and item["spec"] == spec
            and item["prior"] == p.PRIOR
            and item["weights"] == old["weights"]
            and item["source"] == old["source"]
            and item["permutation_layers"] == 40
            and item["undo_layers"] == 2
            and len(item["rows"]) == 16
            and len(item["fold"]) == 38
            and all(
                c == 32 and 0 <= b <= 32 and 158 - 64 * b <= v <= 158
                for c, v, b in item["fold"]
            ),
            "model and input",
        )
        h = old["patch"]["hashes"]
        meta = item["blocks"]
        check(
            meta["originals"]["5"] == h["native"]
            and meta["patches"]["drop"] == h["remove"]
            and meta["patches"]["keep"] == h["only"],
            "repeat 406 parameters",
        )
        for i, row in enumerate(item["rows"]):
            start = 96 * (i // 4)
            first = np.asarray(
                [
                    ord(w[0]) - 33
                    for pair in p.pairs()[start + j : start + 96 : 3]
                    for w in pair
                ]
            )
            validate(row, first)
        jobs.append(item)
    check(
        all(
            all(job[k] == jobs[0][k] for job in jobs)
            for k in ("source36", "blocks", "weights")
        ),
        "identical weights",
    )
    meta = jobs[0]["blocks"]
    return [x["rows"] for x in jobs], {
        "tokens": TOKENS,
        "hashes": hashes,
        "spec": spec,
        "blocks": meta,
        "source36": jobs[0]["source36"],
        "matrix": geometry(meta["matrix"]),
    }
