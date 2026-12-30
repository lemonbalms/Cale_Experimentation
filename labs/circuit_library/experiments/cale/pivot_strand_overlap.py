"""Descriptive overlap of actual switches on the same 415-417 subjects."""

import hashlib
import json
import math
from collections import Counter

from experiments.cale import pivot_filament as p
from experiments.cale import pivot_filament_fit as fit
from experiments.cale import preflight
from experiments.cale.causal_stats import check


def energy(direction):
    check(len(direction) == 8192, "four streams")
    e = [
        math.fsum(v * v for v in direction[i : i + 2048]) for i in range(0, 8192, 2048)
    ]
    return [x / math.fsum(e) for x in e]


def winner(row, j):
    a, b = row["values"][j]
    return row["top"][j][0] if a > b else None


def main(root=p.ROOT):
    data = fit.fit(root)
    check(data == fit.read(root), "fit")
    counts = {panel: Counter() for panel in p.PANELS}
    hashes = {}
    studies = {415: "filament", 416: "spine", 417: "tandem"}
    for j in range(3):
        jobs = {}
        for n, name in studies.items():
            f = f"pivot-{n}/{name}-{j}.json"
            b = (root / f).read_bytes()
            hashes[f] = hashlib.sha256(b).hexdigest()
            check(
                hashes[f] == preflight.read(root / f"pivot-{name}.json")["hashes"][f],
                "source",
            )
            jobs[n] = json.loads(b)
        check(len({job["tokens"] for job in jobs.values()}) == 1, "matched inputs")
        for i in range(1, 24, 2):
            panel = p.PANELS[i // 8]
            words = p.pairs()[(i // 8) * 96 + j : (i // 8 + 1) * 96 : 3]
            a, b, c = [jobs[n]["rows"][i]["scores"] for n in studies]
            check(
                a[p.NATIVE] == b[p.NATIVE] == c[p.NATIVE]
                and a["axis"] == b["axis"]
                and a["15"] == c["15"] == b["15"],
                "shared arms",
            )
            for k, pair in enumerate(words):
                for end in (0, 1):
                    row = 2 * k + end
                    if winner(a[p.NATIVE], row) != ord(pair[end][-1]) - 33:
                        counts[panel]["original_miss"] += 1
                        continue
                    donor = ord(pair[1 - end][-1]) - 33
                    bits = "".join(
                        "1" if winner(scores[arm], row) == donor else "0"
                        for scores, arm in (
                            (a, "15"),
                            (c, "5"),
                            (a, "axis"),
                            (b, "axis.live0"),
                        )
                    )
                    counts[panel][bits] += 1
    check(all(sum(v.values()) == 768 for v in counts.values()), "all endpoints")
    return {
        "scope": "Exploratory intersections of last-letter transfers. Bits in order are full swap, streams 0+2, axis and axis with all three writes frozen. Original misses counted separately. No new statistical claims.",
        "counts": counts,
        "energy": {k: energy(v) for k, v in data["vectors"].items()},
        "hashes": hashes,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True, allow_nan=False))
