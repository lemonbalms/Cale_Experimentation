"""Choose channels without deserializing any held-out activation or score."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_fennel as p
from experiments.cale.causal_stats import check
from experiments.cale.pivot_mint_data import geometry
from experiments.cale.pivot_quill_report import numbers

TOKENS = (
    "d2d9c30d7f7683559fd82a4528a8e015dd93ead0470175e7dea9c0bd054a02e2",
    "fce61367d8cac53716953f276f65635b9c51915ec991b878a742b0f0f796c9ad",
    "726ac0b92bc8f0a97ed7d3cc5b287f3cbff0222f859b169872ab462813e2b74d",
)


def read(root, file, hashes):
    buf = (root / file).read_bytes()
    hashes[file] = hashlib.sha256(buf).hexdigest()
    return json.loads(buf)


def choose(screen, norm, *, by_word=False):
    x = numbers(screen, (2, 96, 512))
    w = numbers(norm, (512,))
    check((w > 0).all(), "nonempty columns")
    means = x.mean(1)
    scores = means.mean(0) if by_word else x.sum((0, 1))
    order = np.lexsort((np.arange(512), -scores)).tolist()
    selected = order[: max(p.SIZES)]
    pool = set(range(len(w))) - set(selected)
    picks = [selected, [], []]
    for j in selected:
        for group in picks[1:]:
            k = min(pool, key=lambda i: (abs(w[i] - w[j]), i))
            pool.remove(k)
            group.append(k)
    ratios = {}
    for n in p.SIZES:
        masses = [np.linalg.norm(w[a[:n]]) for a in picks]
        ratios[str(n)] = [float(v / masses[0]) for v in masses[1:]]
    return {"groups": picks, "rank": order, "means": means.tolist(), "ratios": ratios}


def verify_ratios(frozen, measured):
    """BLAS dot reductions can differ by a few ULPs, never relax an inclusion gate."""
    check(frozen.keys() == measured.keys(), "ratios")
    for n, pair in measured.items():
        for before, after in zip(frozen[n], pair, strict=True):
            check(
                abs(before - after) <= 8 * np.spacing(after)
                and (0.95 <= before <= 1.05) == (0.95 <= after <= 1.05),
                "control norm or eligibility changed",
            )


def check_sets(frozen, exact):
    for a, b in zip(frozen["groups"], exact["groups"], strict=True):
        for n in p.SIZES:
            check(
                len(set(a[:n])) == n and set(a[:n]) == set(b[:n]),
                "tie changes tested membership",
            )
    verify_ratios(frozen["ratios"], exact["ratios"])


def canonical(records):
    values = np.array([[r["rows"][i]["screen"] for r in records] for i in range(2)])
    return choose(values.transpose(0, 2, 1, 3).reshape(2, 96, 512), records[0]["norm"])


def select(root=p.ROOT):
    hashes = {}
    lock = read(root, "pivot-fennel-inputs.json", hashes)
    check(lock == p.spec(), "frozen protocol")
    old = read(root, "pivot-cumin.json", hashes)
    check(
        old["spec"] == p.old.spec() and old["tails"] == p.old.TAILS, "previous protocol"
    )
    records = []
    seals = []
    for j in range(3):
        prior = f"pivot-561/cumin-{j}.json"
        ref = read(root, prior, hashes)
        run = read(root, f"pivot-565/screen-{j}.json", hashes)
        check(
            ref["job"] == run["job"] == j
            and old["hashes"][prior] == hashes[prior]
            and run["spec"] == lock
            and run["prior"] == p.PRIOR
            and run["permutation_layers"] == 40
            and run["undo_layers"] == 2
            and run["blocks"] == ref["blocks"]
            and run["source"] == ref["source"]
            and run["weights"] == ref["weights"]
            and len(run["rows"]) == 18
            and run["tokens"] == TOKENS[j]
            and len(run["fold"]) == 38
            and all(
                a == 36 and 0 <= c <= 36 and 162 - 64 * c <= b <= 162
                for a, b, c in run["fold"]
            ),
            "execution",
        )
        for n, row in enumerate(run["rows"]):
            check(
                set(row) == {"screen" if n < 2 else "sealed", "geometry", "calls"}
                and len(row["calls"]) == 15
                and all(tuple(x) in ((64, 0), (1, 0), (0, 1)) for x in row["calls"])
                and set(row["geometry"]) == set(p.EDGES),
                "isolation",
            )
            for val in row["geometry"].values():
                geometry(numbers(val, (2, 2, 3, 3)))
            if n >= 2:
                check(len(bytes.fromhex(row["sealed"])) == 32, "terminal checksum")
                seals.append(row["sealed"])
        records.append(run)
    check(
        len(set(seals)) == 48 and all(r["norm"] == records[0]["norm"] for r in records),
        "worker alignment",
    )
    values = np.array([[r["rows"][q]["screen"] for r in records] for q in range(2)])
    check(values.shape == (2, 3, 32, 512), "discovery dimensions")
    # Reconstruct the preregistered file exactly. Reject any difference in
    # tested interventions under the raw-sum tie break before reading test data.
    values = values.transpose(0, 2, 1, 3).reshape(2, 96, 512)
    ranking = choose(values, records[0]["norm"], by_word=True)
    exact = choose(values, records[0]["norm"])
    check_sets(ranking, exact)
    result = dict(ranking, hashes=hashes, spec=lock)
    path = root / "pivot-565/ranking.json"
    if path.is_file() and path.stat().st_size:
        frozen = json.loads(path.read_bytes())
        verify_ratios(frozen["ratios"], result["ratios"])
        result["ratios"] = frozen["ratios"]
        check(result == frozen, "locked selection")
    return records, result


if __name__ == "__main__":
    print(json.dumps(select()[1], allow_nan=False, separators=(",", ":")))
