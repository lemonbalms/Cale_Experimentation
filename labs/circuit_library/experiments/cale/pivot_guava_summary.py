"""Apply the predeclared two-sided attribution rule and inventory all forecasts."""

import json
from collections import Counter

from experiments.cale import pivot_guava as p
from experiments.cale.causal_stats import check


def repeated(tests, name):
    votes = [s for s in ("pos", "neg") if tests[s][name] == 8]
    check(len(votes) <= 1, "conflicting signs")
    return votes[0] if votes else None


def paths(tests):
    pairs = {
        **{f"stream{j}": (f"solo{j}", f"omit{j}") for j in range(4)},
        "dot": ("dot", "drop_dot"),
        "energy": ("energy", "drop_energy"),
    }
    result = {"direct": repeated(tests, "direct"), "live": repeated(tests, "live")}
    for key, (first, second) in pairs.items():
        sign = repeated(tests, first)
        result[key] = sign if sign == repeated(tests, second) else None
    result["order"] = {
        k: s for k in p.EFFECTS if "_vs_" in k and (s := repeated(tests, k))
    }
    return result


def quality(records):
    check(len(records) > 0 and len(records) % 2 == 0, "paired panels")
    check(
        all(
            z["pass"]
            == (
                z["relative"] is not None and z["relative"] <= 0.2 and z["sign"] >= 0.85
            )
            for z in records
        ),
        "quality gate",
    )
    return {
        "passed_both": sum(
            a["pass"] and b["pass"]
            for a, b in zip(records[::2], records[1::2], strict=True)
        ),
        "paired_conditions": len(records) // 2,
        "zero_norm": sum(z["relative"] is None for z in records),
        "worst_relative": max(
            (z["relative"] for z in records if z["relative"] is not None), default=None
        ),
        "min_sign": min(z["sign"] for z in records),
        "exact": sum(z["exact"] for z in records),
        "evaluated": 384 * len(records),
    }


def summarize(d):
    check(
        d["spec"] == p.spec() and d["count"] == 230400 and len(d["panels"]) == 320,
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
                for j, name in enumerate(("rounded", "cache"))
            }
            z["coordinate_misses"] = [
                sum(x["coordinate_misses"][j] for x in records) for j in range(4)
            ]
        out["differences" if contrasts else "endpoints"] = z
    return out


if __name__ == "__main__":
    print(
        json.dumps(
            summarize(json.loads((p.ROOT / "pivot-guava.json").read_bytes())),
            indent=2,
            allow_nan=False,
        )
    )
