"""Descriptive top-token transitions. Keep the preregistered strict decision unchanged."""

import hashlib
import json
from collections import Counter

from experiments.cale import pivot_sorrel as p
from experiments.cale import preflight
from experiments.cale.causal_stats import check


def outcome(row):
    if row[7] == row[8]:
        return "tie"
    return {32: "A", 34: "C", 332: "markup", 357: "space_A"}.get(row[5], "other")


def main(root=p.ROOT):
    d = json.loads((root / "pivot-sorrel.json").read_bytes())
    switches = []
    results = []
    for j in range(3):
        name = f"pivot-541/sorrel-{j}.json"
        buf = (root / name).read_bytes()
        check(
            hashlib.sha256(buf).hexdigest() == d["hashes"][name], "measurement digest"
        )
        results.append(json.loads(buf)["rows"])
    for rows in results:
        for i, record in enumerate(rows):
            s = record["routes"]["cross"]["scores"]
            for a, b in zip(s["host"], s["unique3.actual.host"], strict=True):
                if a[5] != b[5]:
                    switches.append([i, a[5:9], b[5:9]])
    check(
        len(switches) == sum(z["unique3"]["flips"] for z in d["parameters"].values()),
        "reader switches",
    )
    transitions = {}
    for panel in range(2):
        i = 7 + 8 * panel
        keys = ("PT", "grid300", "write", "joint")
        counts = {k: Counter() for k in keys}
        for j, pair in enumerate(p.pairs()[96 * panel : 96 * (panel + 1)]):
            idx = 2 * (j // 3) + int(pair[0][-1] != "C")
            check(pair[idx % 2][-1] == "C", "recipient")
            s = results[j % 3][i]["routes"]["cross"]["scores"]
            origin = outcome(s["PT"][idx])
            for k in keys:
                counts[k][origin + "->" + outcome(s[k][idx])] += 1
        for k, table in counts.items():
            expected = d["frames"][f"{i}.C"]["outcomes"][k]
            check(
                sum(table.values()) == 96
                and sum(n for name, n in table.items() if name.endswith("->A"))
                == expected["peer"],
                "strict partner totals",
            )
        transitions[p.PANELS[panel]] = counts
    return {"switches": switches, "from_PT": transitions}


if __name__ == "__main__":
    import sys
    from pathlib import Path

    if len(sys.argv) == 2:
        t = preflight.check_tokenizer(Path(sys.argv[1]))
        for key, text in [(32, "A"), (34, "C"), (332, "**"), (357, " A")]:
            check(t.decode([key]) == text, "competition label")
    print(json.dumps(main(), sort_keys=True, indent=2))
