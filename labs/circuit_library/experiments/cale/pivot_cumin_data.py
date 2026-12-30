"""Require all endpoint scores, checkpoint identities and correction diagnostics."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_cumin as p
from experiments.cale import pivot_pine_data as pine
from experiments.cale.causal_stats import check
from experiments.cale.pivot_clove_data import SOURCE36
from experiments.cale.pivot_mint_data import geometry

TOKENS = [
    "f11d6d0f0d89ad6fd4051b7ecbc35d66bfd2b1d66c5ef9e32ba38d68d53e795c",
    "ef2407f5d27bba50a70fb41019d57c7c9e37bbe39c5540636ff96139ad3f575e",
    "5dfe8eb386c9a16f1254fe6fd065c6e026df0e592e6d42c170cd27ded73c26ba",
]
GEOMETRY = ("h22", *p.EDGES)
SOURCES = p.FIRST[1:]
ENDPOINTS = tuple(k for k in p.MODES if k not in SOURCES)
CROSSED = (*p.CUBE, *p.EXTRA[1:])


def targets(key):
    return p.EDGES[key][1], key + ".plus", key + ".minus"


def validate(row, first):
    check(
        set(row)
        == {
            "live",
            "fixed",
            "positions",
            "precision",
            "early",
            "crossed",
            "geometry",
            "calls",
        }
        and set(row["live"]) == set(p.MODES)
        and set(row["fixed"]) == set(ENDPOINTS)
        and set(row["positions"]) == set(p.FIRST)
        and set(row["precision"]) == set(row["early"]) == set(SOURCES)
        and set(row["crossed"]) == set(p.EDGES)
        and set(row["geometry"]) == set(GEOMETRY),
        "complete design",
    )
    check(
        len(row["calls"]) == 64
        and all((a, b) in ((1, 0), (64, 0), (0, 1)) for a, b in row["calls"]),
        "experts",
    )
    for gram in row["geometry"].values():
        pine.numbers(gram, (2, 2, 3, 3))
        geometry(gram)
    live = row["live"]
    check(row["fixed"]["ref"] == live["ref"], "native clamp")
    scores = [*live.values(), *row["fixed"].values()]
    for edge, (base, _) in p.EDGES.items():
        block = row["crossed"][edge]
        check(set(block) == set(targets(edge)), "rotations")
        for arm, z in block.items():
            check(
                set(z) == set(CROSSED)
                and z["000"] == live[base]
                and z["111"] == live[arm],
                "endpoint recovery",
            )
            scores.extend(z.values())
    pos = {k: pine.numbers(v, (64,)) for k, v in row["positions"].items()}
    for k in SOURCES:
        check(
            set(row["early"][k]) == set(row["precision"][k]) == set(p.P_EDITS),
            "P inventory",
        )
        scores.extend(row["early"][k].values())
        d = pos["ref"] - pos[k]
        shared = (d + d.reshape(32, 2)[:, ::-1].ravel()) / 2
        for kind, want in zip(p.P_EDITS, (shared, d - shared, d), strict=True):
            h, y, err, n = pine.numbers(row["precision"][k][kind], (64, 4)).T
            check(
                np.allclose(h, want, rtol=1e-8, atol=1e-9)
                and (n >= 0).all()
                and (y * y <= n * (1 + 1e-9) + 1e-10).all()
                and (abs(h - y) <= err + 1e-10).all(),
                "P diagnostics",
            )
    pine.check_scores(scores, first)


def load(root):
    hashes = {}

    def read(file):
        buf = (root / file).read_bytes()
        hashes[file] = hashlib.sha256(buf).hexdigest()
        return json.loads(buf)

    ref = read("pivot-lattice.json")
    spec = read("pivot-cumin-inputs.json")
    check(hashes["pivot-lattice.json"] == p.PRIOR and p.spec() == spec, "fixed study")
    jobs = []
    for j in range(3):
        base = f"pivot-406/lattice-{j}.json"
        old = read(base)
        item = read(f"pivot-561/cumin-{j}.json")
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
            and item["source39"] == item["weights"]["down_proj"]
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
        "source39": jobs[0]["source39"],
        "blocks36": jobs[0]["blocks36"],
    }
