"""Validate the 36 and 38 interventions, reset precision, dose and result coverage."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_clove as p
from experiments.cale import pivot_pine_data as pine
from experiments.cale.causal_stats import check
from experiments.cale.pivot_mint_data import geometry

TOKENS = [
    "7dcf0e9d29ea3c8ecd232eb85344563a4c5fea1159b5775db5e29dec16a8fd21",
    "9258e0082848771dff336519c705ee4316c7a47184ab3d77a58760dad779d8d6",
    "8dff59b1374ac30c6a007d8947b57b88f9f8392060c0170e87fe0e11f9f99636",
]
SOURCE36 = "17ea3fdbdfec29553b5b68a1ba1dc6256f09f21b60ca88db7f0876f149ae9862"
GEOMETRY = tuple(k for k in p.PROBES if k != "near")


def validate(row, first):
    check(
        set(row) == {"geometry", "scores", "calls", "signals", "precision"}
        and set(row["geometry"]) == set(GEOMETRY)
        and set(row["scores"])
        == set(row["signals"])
        == set(row["precision"])
        == set(p.MODES),
        "factorial coverage",
    )
    check(
        len(row["calls"]) == 99
        and all((a, b) in ((1, 0), (64, 0), (0, 1)) for a, b in row["calls"]),
        "expert checks",
    )
    for a in row["geometry"].values():
        pine.numbers(a, (2, 2, 3, 3))
        geometry(a)
    for result in row["scores"].values():
        check(set(result) == set(p.ROUTES), "all readouts")
        pine.check_scores(list(result.values()), first)
    ref = row["scores"]["ref"]
    check(all(x == ref["live"] for k, x in ref.items() if k != "P"), "native endpoints")
    errors = pine.numbers([row["precision"][k] for k in p.MODES], (len(p.MODES), 64, 2))
    check(not errors[0].any(), "P baseline")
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


def load(root):
    hashes = {}

    def read(file):
        buf = (root / file).read_bytes()
        hashes[file] = hashlib.sha256(buf).hexdigest()
        return json.loads(buf)

    ref = read("pivot-lattice.json")
    spec = read("pivot-clove-inputs.json")
    check(hashes["pivot-lattice.json"] == p.PRIOR and p.spec() == spec, "fixed study")
    jobs = []
    for j in range(3):
        base = f"pivot-406/lattice-{j}.json"
        old = read(base)
        item = read(f"pivot-557/clove-{j}.json")
        check(
            hashes[base] == ref["hashes"][base]
            and item["job"] == j
            and item["tokens"] == TOKENS[j]
            and item["spec"] == spec
            and item["prior"] == p.PRIOR
            and item["weights"] == old["weights"]
            and item["source"] == old["source"]
            and item["permutation_layers"] == 40
            and item["undo_layers"] == 4
            and len(item["rows"]) == 16
            and len(item["fold"]) == 36
            and item["source36"] == SOURCE36
            and set(item["blocks36"]) == {"21", "22", "23"}
            and len(set(item["blocks36"].values())) == 3
            and all(len(bytes.fromhex(x)) == 32 for x in item["blocks36"].values())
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
            for k in ("blocks36", "source36", "blocks", "weights")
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
        "blocks36": jobs[0]["blocks36"],
    }
