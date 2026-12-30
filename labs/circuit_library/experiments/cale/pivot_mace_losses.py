"""Post hoc analysis of displaced correct outputs on the single-B lists."""

import hashlib
import json
from collections import Counter

from experiments.cale import pivot_mace as p
from experiments.cale.causal_stats import check


def hit(y):
    return y[7] > y[8] and y[4] == y[7]


def winner(y, tokens, cue):
    if y[7] == y[8]:
        return "tie"
    if hit(y):
        return "correct"
    top = int(y[5])
    if top == tokens[5 - cue]:
        return "opposite"
    if top in tokens[1:5]:
        return "interior"
    return "outside"


def report(root=p.ROOT):
    d = json.loads((root / "pivot-mace.json").read_bytes())
    counts = {
        k: Counter()
        for k in ("loss", "baseline", "exposed", "lost_routes", "100", "101", "110")
    }
    n = 0
    for j in range(3):
        name = f"pivot-601/trace-{j}.json"
        data = (root / name).read_bytes()
        check(hashlib.sha256(data).hexdigest() == d["hashes"][name], "scores")
        for i, row in enumerate(json.loads(data)["rows"]):
            if i // 4 % 3:
                continue
            seq = [w for group in p.words(i)[j::3] for w in group]
            cue = 5 * (i % 2)
            arm = row["arms"]["axis"]
            for k, (w, b) in enumerate(zip(seq, row["baseline"], strict=True)):
                tokens = [ord(ch) - 33 for ch in w]
                live = arm["scores"]["111"][k]
                counts["baseline"][winner(b, tokens, cue)] += 1
                n += 1
                routes = str(arm["r38"][k]) + str(arm["r39"][k])
                counts["exposed"][routes] += 1
                if hit(b) and not hit(live):
                    counts["loss"][winner(live, tokens, cue)] += 1
                    counts["lost_routes"][routes] += 1
                for ref in ("100", "101", "110"):
                    change = int(hit(live)) - int(hit(arm["scores"][ref][k]))
                    counts[ref][{-1: "loss", 0: "same", 1: "gain"}[change]] += 1
    check(n == 1536, "paired inputs")

    def wins(key):
        return sum(
            sum(r["matrix"][key][i][0] for i in range(3))
            for label, a in d["frames"].items()
            if ".change." in label
            for r in a.values()
        )

    check(wins("000") == counts["baseline"]["correct"], "baseline")
    check(
        sum(counts["loss"].values())
        == sum(
            sum(r["matrix"]["111"][0][1:])
            for key, f in d["frames"].items()
            if ".change." in key
            for r in f.values()
        ),
        "live losses",
    )
    for ref in ("100", "101", "110"):
        check(
            wins("111") - wins(ref) == counts[ref]["gain"] - counts[ref]["loss"],
            "restored hits",
        )
    return counts


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True))
