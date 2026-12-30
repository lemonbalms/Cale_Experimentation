"""Standalone paired score explorer with every held-out stem, no network calls."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_oak as p
from experiments.cale import pivot_oak_data as d
from experiments.cale.causal_stats import check

STATES = ("native", "drop", "pair", "other", "direct", "live")
ROWS = ("original", *p.EDITS)


def build(root=p.ROOT):
    report = json.loads((root / "pivot-oak.json").read_bytes())
    check(
        report["spec"] == p.spec() and report["count"] == 5088, "registered contrasts"
    )
    for name, h in report["hashes"].items():
        check(hashlib.sha256((root / name).read_bytes()).hexdigest() == h, "raw data")
    jobs = [
        json.loads((root / f"pivot-453/oak-{j}.json").read_bytes())["rows"]
        for j in range(3)
    ]
    labels = {}
    points = {}
    for i in range(1, 24, 2):
        group = i // 8
        words = p.pairs()[96 * group : 96 * (group + 1)]
        frame = ".".join((p.GROUPS[group], *p.FRAMES[i % 8][:2]))
        f = report["frames"][frame]
        trial = d.align(jobs, i)
        for j, y in enumerate(p.PANELS[group]):
            axis = y + ("*" if group == 2 else "")
            labels[axis] = [next(w for w in q if w[-1] == y) for q in words]
            for kind in p.SWAPS:
                entry = f["readings"][kind][0]
                states = trial["data"][kind]
                grid = []
                for key in STATES:
                    bank = (
                        trial["data"][p.NATIVE]["native"]
                        if key == "native"
                        else states[key]
                    )
                    stack = []
                    for k in ROWS:
                        z = bank[k]
                        lead = d.margin(z, trial["truth"])[:, j]
                        values = np.stack(
                            [d.win(z)[:, j], z[:, j, 2] - z[:, j, 0], lead], axis=1
                        )
                        stack.append([[int(a), b, c] for a, b, c in values])
                    grid.append(stack)
                points[".".join([axis, kind, *p.FRAMES[i % 8][:2]])] = {
                    "baseline": f["baseline"][0],
                    "states": entry["states"],
                    "recovery": entry["recovery"],
                    "delta": entry["delta"],
                    "tests": f["contrasts"][kind][j]["verdict"],
                    "grid": grid,
                }
    template = (root / "pivot-oak.html.in").read_text()
    check(template.count("@@DATA@@") == 1 and len(points) == 48, "all treatments")
    data = {"labels": labels, "states": STATES, "rows": ROWS, "points": points}
    return template.replace(
        "@@DATA@@",
        json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
