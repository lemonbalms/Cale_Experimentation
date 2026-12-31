"""Descriptive checks on paired errors and the number of distinct stems behind them."""

import hashlib
import json
from collections import Counter, defaultdict

from experiments.cale import pivot_lovage as p
from experiments.cale.causal_stats import check


def strict(x):
    return x[0] == x[6] and x[6] > x[7]


def compare(rows):
    totals = Counter()
    transitions = defaultdict(Counter)
    stems = defaultdict(set)
    for stem, base, count, scores in rows:
        initial = strict(base)
        changed = strict(scores["d7"])
        hits = initial and not changed
        totals["inputs"] += 1
        totals["wins"] += initial
        totals["losses"] += hits
        if initial:
            band = "narrow" if base[6] - base[7] <= p.CUTOFF else "wide"
            stems[band].add(stem)
            if hits:
                stems["lost_" + band].add(stem)
                stems["any_loss"].add(stem)
                y = scores["d7"]
                if y[6] > y[7] and count == 1:
                    stems["unique"].add(stem)
                    if y[4] == base[5]:
                        stems["runner"].add(stem)
                    else:
                        stems["other"].add(stem)
        for k, row in scores.items():
            win = strict(row)
            v = transitions[k]
            v["wins"] += win
            v["regained"] += hits and win
            v["also_lost"] += hits and not win
            v["new_loss"] += initial and changed and not win
            v["new_gain"] += not initial and win
            v["same_top"] += row[4] == base[4] and row[6] > row[7] and base[6] > base[7]
    for v in transitions.values():
        check(
            v["regained"] + v["also_lost"] == totals["losses"]
            and v["wins"]
            == totals["wins"] - v["also_lost"] - v["new_loss"] + v["new_gain"],
            "paired reconstruction",
        )
    keys = (
        "narrow",
        "wide",
        "lost_narrow",
        "lost_wide",
        "any_loss",
        "unique",
        "runner",
        "other",
    )
    return {
        "totals": dict(totals),
        "transitions": dict(transitions),
        "stems": {k: len(stems[k]) for k in keys},
    }


def main(root=p.ROOT):
    data = json.loads((root / "pivot-lovage.json").read_bytes())
    groups = defaultdict(list)
    for j in range(3):
        name = f"pivot-609/trace-{j}.json"
        payload = (root / name).read_bytes()
        check(
            hashlib.sha256(payload).hexdigest() == data["hashes"][name],
            "source identity",
        )
        for i, r in enumerate(json.loads(payload)["rows"]):
            if (i // 4) % 3 != 0:
                continue
            panel = str(1 + i // 12)
            for k, (x, n) in enumerate(
                zip(r["baseline"], r["second_count"], strict=True)
            ):
                letter = "BX"[k % 2 ^ i % 2]
                arm = {tag: v[k] for tag, v in r["arms"]["axis"]["scores"].items()}
                for label in ("all", letter, panel + letter):
                    groups[label].append(((panel, k // 2 * 3 + j), x, n, arm))
    out = {label: compare(rows) for label, rows in groups.items()}
    for panel, block in data["transfer"].items():
        for letter in "BX":
            v = out[panel + letter]["totals"]
            orig = block["d7"][letter]
            check(
                v["inputs"] == 384
                and v["wins"] == orig["narrow"] + orig["wide"]
                and v["losses"] == orig["lostN"] + orig["lostW"],
                "panel",
            )
    for key, items in out["all"]["transitions"].items():
        matches = sum(
            sum(a[0] for a in f["matrix"][key])
            for name, pair in data["frames"].items()
            if ".change." in name
            for f in pair.values()
        )
        check(items["wins"] == matches, "transition counts")
    return out


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True))
