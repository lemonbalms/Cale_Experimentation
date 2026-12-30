"""Choose a descriptive stress subset using only unedited logits. Keep all rows."""

import json

import numpy as np

from experiments.cale import pivot_anise as p
from experiments.cale import pivot_sumac_report as parent
from experiments.cale.causal_stats import check

TOKENS = [
    "1c4fe328afff8040162a5aaa253ad4ad6e85d5b415e7bf66a59af80989b5cf7a",
    "2243d2bb8e9983b749591fac4154005d9a41533610cef54d86a13d385740a50e",
    "3a5c9e667ddda43c79edb7b66dc030a8b3b421d4d80a7d4c5479ec0925b2facf",
]


def lowest(z, truth):
    margins = z[:, 4] - np.where(z[:, 5] == truth, z[:, 8], z[:, 7])
    check(margins.shape == (96,) and np.isfinite(margins).all(), "signed leads")
    return margins.argsort(kind="stable")[:12].tolist()


def truth(i):
    return np.array(
        [
            [ord(w[5 * (i % 2)]) - 33 for w in pair]
            for pair in p.words(i // 12, i // 4 % 3)
        ]
    )


def freeze(root=p.ROOT):
    hashes = {}

    def read(k):
        return parent.prior.read(root, k, hashes)

    spec = read("pivot-anise-inputs.json")
    prev = read("pivot-sumac.json")
    check(
        spec == p.spec()
        and prev["spec"] == p.old.spec()
        and prev["tails"] == p.old.TAILS,
        "prior",
    )
    records = []
    seals = set()
    for j in range(3):
        name = f"pivot-569/trace-{j}.json"
        ref = read(name)
        r = read(f"pivot-573/trace-{j}.json")
        check(
            hashes[name] == prev["hashes"][name]
            and r["spec"] == spec
            and r["job"] == j
            and r["weights"] == ref["weights"]
            and r["blocks"] == ref["blocks"]
            and r["source"] == ref["source"]
            and r["tokens"] == TOKENS[j]
            and r["permutation_layers"] == 40
            and r["undo_layers"] == 2
            and len(r["rows"]) == 24
            and len(r["fold"]) == 38
            and all(
                a == 48 and 0 <= c <= 48 and 174 - 64 * c <= b <= 174
                for a, b, c in r["fold"]
            ),
            "execution",
        )
        for i, t in enumerate(r["rows"]):
            check(
                len(t["calls"]) == 9
                and all(tuple(x) in ((64, 0), (1, 0), (0, 1)) for x in t["calls"])
                and len(bytes.fromhex(t["sealed"])) == 32,
                "execution calls",
            )
            parent.prior.numbers(t["geometry"], (2, 2, 3, 3))
            parent.check_scores([t["baseline"]], truth(i)[j::3].ravel())
            seals.add(t["sealed"])
        records.append(r)
    check(len(seals) == 72, "unique terminal states")
    selected = []
    for i in range(24):
        native = parent.interleave([x["rows"][i]["baseline"] for x in records])
        selected.append([lowest(native[:, z], truth(i)[:, z]) for z in range(2)])
    return records, {"spec": spec, "hashes": hashes, "selected": selected}


if __name__ == "__main__":
    print(json.dumps(freeze()[1], separators=(",", ":"), allow_nan=False))
