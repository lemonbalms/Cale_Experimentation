"""Standalone clean answer viewer with measured angles and per-recipient movements."""

import json

from experiments.cale import pivot_plane_report as r
from experiments.cale import preflight
from experiments.cale.causal_stats import check


def build(root=r.p.ROOT):
    summary = preflight.read(root / "pivot-plane.json")
    check(summary["spec"] == r.p.spec(), "plane spec")
    rows = {}
    for j in range(3):
        path = root / f"pivot-378/plane-{j}.json"
        hashes = {}
        raw = r.atlas.prev.screen.raw.read(path, hashes)
        check(all(summary["hashes"][k] == h for k, h in hashes.items()), "raw record")
        for item in raw["records"]:
            scores = item["scores"]
            full = item["full"]
            outcomes = []
            q = r.p.panels()[1 + (item["item"] - 96) // 192][(item["item"] - 96) % 192]
            for i in range(4):
                values = []
                for arm in range(21):
                    source = full if arm >= 16 else scores
                    index = (arm - 16 if arm >= 16 else arm) * 4 + i
                    first, second = source["values"][index]
                    winner = source["top"][index][0]
                    answer = ord(q[i][-1]) - 65
                    gap = source["letters"][index][answer] - (
                        second if winner == 32 + answer else first
                    )
                    values.append([winner if first > second else -1, gap])
                outcomes.append(values)
            rows[item["item"]] = outcomes
    check(set(rows) == set(range(96, 480)), "rows")
    data = {"summary": summary, "rows": [rows[j] for j in range(96, 480)]}
    text = json.dumps(data, separators=(",", ":"), allow_nan=False)
    styles = (
        (root / "pivot-atlas.html.in")
        .read_text()
        .split("<style>")[1]
        .split("</style>")[0]
    )
    template = (root / "pivot-plane.html.in").read_text()
    check("<" not in text and template.count("@@ROWS@@") == 1, "data")
    return template.replace("@@STYLE@@", styles).replace("@@ROWS@@", text)


if __name__ == "__main__":
    print(build(), end="")
