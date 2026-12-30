"""Describe where the top prediction went. Exploratory analysis of archived 412 rows."""

import hashlib
import json
from collections import Counter

from experiments.cale import pivot_weave as p
from experiments.cale.causal_stats import check

ARMS = (*map(str, range(16)), *(m for m in p.MIX if "_" in m), "swap")


def locate(arm):
    if arm == "swap":
        return "native.swap", 0
    if arm.isdigit():
        bits = int(arm)
        if bits >= 8:
            return p.label(15 ^ bits, "y"), 1
    return p.label(arm, "x"), 0


def classify(score, i, target, donor):
    values = score["values"][i]
    if values[0] == values[1]:
        return "tie"
    winner = score["top"][i][0]
    if winner == ord(target) - 33:
        return "correct"
    return "donor" if winner == ord(donor) - 33 else "other"


def count(jobs, words, index, arm):
    key, flip = locate(arm)
    totals = Counter(
        dict.fromkeys(
            ("correct", "donor", "other", "tie", "correct_to_donor", "both_to_donor"), 0
        )
    )
    for i, pair in enumerate(words):
        scores = jobs[i % 3]["rows"][index]["scores"]
        switched = []
        for j in (0, 1):
            row = 2 * (i // 3) + j
            recipient = pair[j][-1 if index % 2 else 0]
            alternate = pair[1 - j][-1]
            old = classify(scores["native.clean"], row, recipient, alternate)
            new = classify(scores[key], row ^ flip, recipient, alternate)
            totals[new] += 1
            switched.append(old == "correct" and new == "donor")
        totals["correct_to_donor"] += sum(switched)
        totals["both_to_donor"] += int(all(switched))
    check(
        sum(totals[k] for k in ("correct", "donor", "other", "tie")) == 192,
        "complete endpoints",
    )
    return dict(totals)


def main(root=p.ROOT):
    report = (root / "pivot-weave.json").read_bytes()
    d = json.loads(report)
    check(d["spec"] == p.spec(), "source spec")
    jobs = []
    for j in range(3):
        f = f"pivot-412/weave-{j}.json"
        b = (root / f).read_bytes()
        check(hashlib.sha256(b).hexdigest() == d["hashes"][f], "job digest")
        job = json.loads(b)
        check(
            job["job"] == j and all(row["prefix_checks"] == 4 for row in job["rows"]),
            "complement coverage",
        )
        jobs.append(job)
    frames = {}
    for i, (name, frame) in enumerate(d["frames"].items()):
        group = i // 8
        check(name == ".".join((p.PANELS[group], *p.FRAMES[i % 8])), "frame order")
        words = p.pairs()[96 * group : 96 * (group + 1)]
        frames[name] = {}
        for arm in ARMS:
            totals = count(jobs, words, i, arm)
            key, flip = locate(arm)
            if not flip:
                wins = sum(v["wins"] for v in frame["scores"][key].values())
                check(wins == totals["correct"], "strict wins")
            frames[name][arm] = totals
    return {
        "source": hashlib.sha256(report).hexdigest(),
        "scope": "Exploratory top-choice counts after 412. Donor always means the opposite ending. On first questions it is a distractor. Each frame uses 96 stems in both directions. A tie is counted separately. Masks with bit 8 use reciprocal rows, not new trials.",
        "frames": frames,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
