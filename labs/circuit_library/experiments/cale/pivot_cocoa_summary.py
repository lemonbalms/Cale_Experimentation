"""Inventory conditional scale effects, precision thresholds and native behavior."""

import json
from collections import Counter

from experiments.cale import pivot_cocoa as p
from experiments.cale.causal_stats import check
from experiments.cale.pivot_guava_summary import quality, repeated


def paths(tests):
    pairs = {}
    for label in p.GROUPS:
        pairs["stream" + label] = ("solo" + label, "omit" + label)
        for term in ("dot", "energy"):
            pairs[term + label] = (term + label, "drop_" + term + label)
    result = {"direct": repeated(tests, "direct"), "live": repeated(tests, "live")}
    for key, (first, second) in pairs.items():
        sign = repeated(tests, first)
        result[key] = sign if sign == repeated(tests, second) else None
    result["order"] = {
        k: s for k in p.EFFECTS if "_vs_" in k and (s := repeated(tests, k))
    }
    return result


def combine_behavior(items):
    check(len(items) == 4 and all("behavior" in x for x in items), "native coverage")
    result = {}
    for key in p.BEHAVIOR:
        z = [row["behavior"][key] for row in items]
        result[key] = {
            k: sum(r[k] for r in z)
            for k in ("correct", "strict", "ties", "lost", "gained")
        }
        for k in ("margin", "gap", "gap_change"):
            result[key][k] = sum(r[k] for r in z) / 4
    return result


def certified(d, k):
    for kind in ("endpoints", "differences"):
        part = d[kind]
        for by_method in (*part["signals"].values(), part["scales"]):
            item = by_method[k]
            if item["passed_both"] != item["paired_conditions"]:
                return False
    return True


def summarize(d):
    check(
        d["spec"] == p.spec() and d["count"] == 399360 and len(d["panels"]) == 320,
        "measurements",
    )
    groups = {}
    for tag in d["counts"]:
        pair = "AC" if tag[0] in "AC" else "BD"
        groups[tag] = [d["panels"][pair + str(i) + "." + tag] for i in (1, 2)]
    check(len(groups) == 160, "inventory")
    out = {"paths": {tag: paths(z) for tag, z in d["counts"].items()}}
    for contrasts in (False, True):
        tags = [tag for tag in groups if (".cue." in tag) == contrasts]
        records = [row for tag in tags for row in groups[tag]]
        check(len(records) == (192 if contrasts else 128), "regime")
        z = {
            "signals": {
                key: {
                    m: quality([r["signals"][key][m] for r in records])
                    for m in p.METHODS
                }
                for key in p.TARGETS
            }
        }
        z["scales"] = {
            m: quality([r["inverse"][j][m] for j in range(4) for r in records])
            for m in p.METHODS
        }
        z["paired_error"] = {}
        for left, right in p.ERROR_PAIRS:
            for metric in p.TARGETS:
                name = f"{left}_vs_{right}.{metric}"
                votes = Counter(
                    repeated(d["counts"][k], name) or "unresolved" for k in tags
                )
                z["paired_error"][name] = dict(votes)
        if not contrasts:
            z["both_states_exact"] = {
                name: sum(x["both_exact"][j] for x in records)
                for j, name in enumerate(p.METHODS)
            }
            z["coordinate_misses"] = [
                sum(x["coordinate_misses"][j] for x in records) for j in range(12)
            ]
        out["differences" if contrasts else "endpoints"] = z
    out["formats_passing"] = [k for k in p.METHODS if certified(out, k)]
    out["native"] = {}
    for pair in ("AC", "BD"):
        for g in p.CHANNELS:
            for mat in p.MATRICES:
                for cue in ("first", "last"):
                    key = f"{g}.{mat}.{cue}.own"
                    items = [item for c in pair for item in groups[c + "." + key]]
                    out["native"][pair + "." + key] = combine_behavior(items)
    return out


if __name__ == "__main__":
    print(
        json.dumps(
            summarize(json.loads((p.ROOT / "pivot-cocoa.json").read_bytes())),
            indent=2,
            allow_nan=False,
        )
    )
