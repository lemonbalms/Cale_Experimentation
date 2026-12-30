"""Post hoc paired transitions for the same inputs before and after restoring each write."""

import hashlib
import json
from collections import Counter, defaultdict
from statistics import median

from experiments.cale import pivot_clary as p
from experiments.cale.causal_stats import check


def win(y):
    return y[0] == y[11] and y[11] > y[12]


def margin(y):
    return y[0] - (y[12] if y[0] == y[11] else y[11])


def compare(items):
    # Each item is a stem, baseline score row and a map of changed conditions.
    n = Counter()
    by_key = defaultdict(Counter)
    margins = defaultdict(list)
    changed = set()
    for stem, x, variants in items:
        y = variants["1111"]
        native, total = win(x), win(y)
        lost = native and not total
        n.update(
            {
                "inputs": 1,
                "baseline": native,
                "total": total,
                "lost": lost,
                "gained": total and not native,
            }
        )
        if lost:
            changed.add(stem)
            if y[11] == y[12]:
                tag = "tie"
            elif y[11] == y[7]:
                tag = "outside"
            elif y[11] == max(y[3:7]):
                tag = "interior"
            else:
                check(y[11] == y[1], "unexpected winner")
                tag = "opposite"
            n[tag] += 1
            n["previous_runner_up"] += int(tag != "tie" and x[10] == y[9])
            n["opposite_still_lower"] += int(y[0] > y[1])
        if native:
            margins["lost" if lost else "retained"].append(margin(x))
        for key, row in variants.items():
            ok = win(row)
            by_key[key].update(
                {
                    "wins": ok,
                    "lost_again": lost and not ok,
                    "regained": lost and ok,
                    "new_loss": native and total and not ok,
                    "other_gain": not native and not total and ok,
                    "other_loss": not native and total and not ok,
                }
            )
    for a in by_key.values():
        check(
            a["lost_again"] + a["regained"] == n["lost"]
            and a["wins"] - n["total"]
            == a["regained"] + a["other_gain"] - a["new_loss"] - a["other_loss"],
            "paired totals",
        )
    return {
        "counts": dict(n),
        "stems_with_losses": len(changed),
        "native_margin_median": {k: median(a) for k, a in margins.items()},
        "by_key": dict(by_key),
    }


def report(root=p.ROOT):
    d = json.loads((root / "pivot-clary.json").read_bytes())
    cohorts = defaultdict(list)
    for j in range(3):
        file = f"pivot-605/trace-{j}.json"
        data = (root / file).read_bytes()
        check(hashlib.sha256(data).hexdigest() == d["hashes"][file], "scores")
        for i, row in enumerate(json.loads(data)["rows"]):
            if i // 4 % 3:
                continue
            panel = i // 12 + 1
            for k, x in enumerate(row["baseline"]):
                stem = (panel, (k // 2) * 3 + j)
                label = "B" if k % 2 == i % 2 else "X"
                values = {
                    key: rows[k] for key, rows in row["arms"]["axis"]["scores"].items()
                }
                for tag in ("all", label, "panel" + str(panel)):
                    cohorts[tag].append((stem, x, values))
    out = {k: compare(a) for k, a in cohorts.items()}
    for group, result in out.items():
        selected = []
        for name, pair in d["frames"].items():
            panel, context, _, cue = name.split(".")
            if context != "change":
                continue
            for z, fr in pair.items():
                label = "B" if z == cue else "X"
                if group in ("all", "panel" + panel, label):
                    selected.append(fr)
        check(
            result["counts"]["inputs"]
            == len(selected) * 96
            == (1536 if group == "all" else 768),
            "coverage",
        )
        for key in p.SCORES:
            check(
                sum(line[0] for fr in selected for line in fr["matrix"][key])
                == result["by_key"][key]["wins"],
                "matched strict wins",
            )
        check(
            result["counts"]["lost"]
            == sum(sum(fr["losses"]["1111"]) for fr in selected),
            "source losses",
        )
    return out


if __name__ == "__main__":
    print(json.dumps(report(), allow_nan=False, sort_keys=True))
