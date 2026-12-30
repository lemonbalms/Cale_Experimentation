"""Descriptive only. Attribute changes in strict accuracy to specific native cases."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_cassia as p
from experiments.cale.causal_stats import check


def counts(before, pred, truth, after):
    target = truth == 33
    unique = before[:, 7] > before[:, 8]
    top = before[:, 5]
    win = (top == truth) & unique
    other = unique & ((top == 33) != target)
    read = pred == np.where(target, 1, -1)
    strata = {
        "hit": win,
        "tie": ~unique,
        "missB": target & other,
        "extraB": ~target & other,
        "other": unique & ~win & ~other,
    }
    check((np.stack(list(strata.values())).sum(0) == 1).all(), "exhaustive strata")
    groups = {}
    for tag, idx in strata.items():
        row = {"n": int(idx.sum()), "reader": int(read[idx].sum()), "changes": {}}
        for key, score in after.items():
            strict = (score[:, :, 7] > score[:, :, 8]) & (
                score[:, :, 5] == truth[None, :]
            )
            diff = strict != win
            row["changes"][key] = {
                "all": diff[:, idx].sum(1).tolist(),
                "reader_right": diff[:, idx & read].sum(1).tolist(),
            }
        groups[tag] = row
    return groups


def report(root=p.ROOT):
    d = json.loads((root / "pivot-cassia.json").read_bytes())
    jobs = []
    for j in range(3):
        k = f"pivot-593/cassia-{j}.json"
        data = (root / k).read_bytes()
        check(hashlib.sha256(data).hexdigest() == d["hashes"][k], "measurements")
        jobs.append(json.loads(data)["rows"])
    groups = {}
    for c in (*p.CONTEXTS, "all"):
        before, truth, pred = [], [], []
        scores = {k: [] for k in p.MOVES}
        for i in range(24):
            if c != "all" and p.CONTEXTS[p.indices(i)[1]] != c:
                continue
            for j, records in enumerate(jobs):
                row = records[i]
                before.extend(row["baseline"])
                pred.extend(row["prediction"])
                truth.extend(
                    ord(w[p.position(i)]) - 33
                    for pair in p.words(i)[j::3]
                    for w in pair
                )
                for key, group in scores.items():
                    group.append(np.asarray(row["arms"][key]))
        groups[c] = counts(
            np.asarray(before),
            np.asarray(pred),
            np.asarray(truth),
            {k: np.concatenate(v, 1) for k, v in scores.items()},
        )
        frames = [
            v
            for key, f in d["frames"].items()
            if c == "all" or key.split(".")[1] == c
            for v in f.values()
        ]
        check(
            groups[c]["hit"]["n"] == sum(sum(v["wins"]) for v in frames), "native wins"
        )
        for k in p.MOVES:
            lost = np.array(groups[c]["hit"]["changes"][k]["all"])
            gained = sum(
                np.array(q["changes"][k]["all"])
                for name, q in groups[c].items()
                if name != "hit"
            )
            check(
                np.array_equal(
                    np.stack([lost, gained], 1),
                    np.sum([v["moves"][k] for v in frames], 0),
                ),
                "reconciled changes",
            )
    return groups


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True))
