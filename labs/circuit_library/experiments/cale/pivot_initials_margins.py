"""Descriptive post hoc check. Does U-C movement also travel relative to gold?"""

import json

import numpy as np

from experiments.cale import pivot_initials_replay as h
from experiments.cale import pivot_initials_verify as v
from experiments.cale.causal_stats import check

RIVALS = {"U": 9, "C": 10, "near": 1}
ROUTES = ("word34", "markers", "late", "tail", "last", "~late", "~markers", "mean")


def summarize(y, arms):
    # Pair all scores before reducing them. Exactly the same ordered prompts and
    # placements in both directions, including ties and misclassifications.
    check(
        y.ndim == 4
        and y.shape[:2] == (2, len(arms))
        and y.shape[-1] == 13
        and arms[0] == "native",
        "axes",
    )
    out = {"pairs": y.shape[2]}
    for k, col in RIVALS.items():
        margin = y[..., 0] - y[..., col]
        n = margin[:, 0]
        change = n[1] - n[0]
        power = np.square(change).sum()
        check(power > 0, "movement")
        routes = {}
        for key in ROUTES:
            op = margin[:, arms.index(key.lstrip("~"))]
            if key.startswith("~"):
                op = op[::-1]
            routes[key] = (1 - np.square(op - n[::-1]).sum(1) / power).tolist()
        out[k] = {
            "means": n.mean(1).tolist(),
            "delta": float(change.mean()),
            "routes": routes,
        }
    return out


def run(root):
    doc = json.loads((root / "pivot-initials.json").read_bytes())
    after = json.loads((root / "pivot-initials-replay.json").read_bytes())
    y, _, m = v.load(root)
    z, mask, e = h.load(root)
    check(
        doc["sources"] == m["sources"] and after["sources"] == e["sources"],
        "registered data",
    )
    result = {
        "fresh": [summarize(a.reshape(2, len(v.p.ARMS), -1, 13), v.p.ARMS) for a in y],
        "past": [
            summarize(row[:, :, select, :], h.c.ARMS)
            for row, select in zip(z, mask, strict=True)
        ],
    }
    for t in result["fresh"] + result["past"]:
        check(np.isfinite(t["U"]["delta"] - t["C"]["delta"]), "valid contrasts")
    return result


if __name__ == "__main__":
    data = run(v.p.ROOT)
    print("Exploratory. Order = fresh 2 sequence first, 713, 720, 726, 732. U absent.")
    for row in [data["fresh"][6], *data["past"]]:
        print(row["pairs"])
        for k in RIVALS:
            m = row[k]
            print(
                k,
                *(
                    format(z, ".4f")
                    for z in [
                        *m["means"],
                        m["delta"],
                        *m["routes"]["markers"],
                        *m["routes"]["late"],
                    ]
                ),
            )
