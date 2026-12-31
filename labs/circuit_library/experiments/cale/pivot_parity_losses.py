"""Descriptive loss audit. A lost strict win need not flip to the opposite endpoint."""

import json

import numpy as np

from experiments.cale import pivot_parity as p
from experiments.cale import pivot_parity_report as report
from experiments.cale import pivot_parity_verify as verify
from experiments.cale.causal_stats import check


def strict(y):
    return (y[:, 0] == y[:, 4]) & (y[:, 4] > y[:, 5])


def classify(native, edited, donor):
    good = strict(native)
    loss = good & ~strict(edited)
    tie = edited[:, 4] == edited[:, 5]
    won = (edited[:, 1] == edited[:, 4]) & ~tie
    masks = {
        "rival": loss & won,
        "other": loss & ~tie & ~won,
        "targetTied": loss & tie & (edited[:, 0] == edited[:, 4]),
        "othersTied": loss & tie & (edited[:, 0] < edited[:, 4]),
    }
    check(np.array_equal(sum(masks.values()), loss), "lost answer partition")
    back = strict(donor)
    return {
        **{k: int(v.sum()) for k, v in masks.items()},
        "lost": int(loss.sum()),
        "runnerWon": int((loss & ~tie & (edited[:, 2] == native[:, 3])).sum()),
        "lostNear": int((loss & (native[:, 4] - native[:, 5] <= 1)).sum()),
        "winsNear": int((good & (native[:, 4] - native[:, 5] <= 1)).sum()),
        "back": int((loss & back).sum()),
        "rivalBack": int((masks["rival"] & back).sum()),
        "newLoss": int((good & ~loss & ~back).sum()),
    }


def run(root=p.ROOT):
    jobs, meta = verify.load(root)
    doc = json.loads((root / "pivot-parity.json").read_bytes())
    check(all(doc[k] == v for k, v in meta.items()), "source mismatch")
    out = {}
    for c, panel in enumerate(p.PANELS):
        out[panel] = {}
        for head in p.GROUPS:
            group = {}
            for kind in ("cut", "flip"):
                parts = {}
                for w, label in enumerate(p.LABELS):
                    rows = [
                        row["live"]
                        for job in jobs
                        for i, row in enumerate(job)
                        if p.indices(i)[1:3] == (c, w)
                    ]
                    arrays = [
                        np.concatenate([r[key] for r in rows])
                        for key in ("native", head + "." + kind, head + ".borrow")
                    ]
                    check(all(v.shape == (768, 8) for v in arrays), "orientation")
                    parts[label] = classify(*arrays)
                total = report.core.add_fields(list(parts.values()))
                main = doc["summary"][c]["live"][head]["repairs"][kind]
                check(all(total[k] == v for k, v in main.items()), "repair counts")
                group[kind] = {"total": total, "words": parts}
            out[panel][head] = group
    return out


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
