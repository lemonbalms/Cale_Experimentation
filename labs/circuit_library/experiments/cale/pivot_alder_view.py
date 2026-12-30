"""Build a compact network-free explorer of measured cells and strict transitions."""

import hashlib
import json

from experiments.cale import pivot_alder as p
from experiments.cale.causal_stats import check


def reduce_path(row, k):
    effect = row["impacts"][k]
    return {
        "eligible": row["eligible"],
        "shares": {name: y[1][0] for name, y in effect["shapley"].items()},
        "passes": {name: row["verdict"]["shapley." + name] for name in p.BITS},
        "native": effect["detail"]["native"][1][0],
        "drop": effect["detail"]["drop"][1][0],
        "live": row["live"]["protected"][1],
        "only": effect["detail"]["only404"][1][0],
        "states": {
            key: {
                e: {q: data[q][1] for q in ("C", "lead", "wins")}
                for e, data in items.items()
                if e in ("original", "protected")
            }
            for key, items in row["states"].items()
        },
    }


def reduce_frame(row, k):
    data = row["readings"][k][0]
    rec = data["recovery"]
    z = row["contrasts"][k][1]
    return {
        "ok": row["baseline"][0]["original"]["wins"][1],
        "risk": rec["risk"][1],
        "counts": {q: y[1] for q, y in rec["original"].items()},
        "retained": {q: y[1] for q, y in rec["live_retained"].items()},
        "signal": {q: y[1] for q, y in data["delta"]["live"].items()},
        "tests": {q: z["tests"][q + ".more"] for q in p.TESTS},
        "passed": z["verdict"]["loss"],
        "origin": z["origin_mae"],
    }


def build(root=p.ROOT):
    report = json.loads((root / "pivot-alder.json").read_bytes())
    check(report["count"] == 16128 and len(report["meta"]) == 4, "report scope")
    for i, item in enumerate(report["meta"]):
        check(item["spec"] == p.spec(i), "fixed inputs")
        for name, h in item["hashes"].items():
            check(
                hashlib.sha256((root / name).read_bytes()).hexdigest() == h,
                "raw score hash",
            )
    paths = {}
    frames = {}
    for tag, arms in report["paths"].items():
        for k, pair in arms.items():
            key = f"{tag}.{k}"
            paths[key] = {pos: reduce_path(row, k) for pos, row in pair.items()}
            frames[key] = reduce_frame(report["frames"][tag], k)
    check(len(frames) == 24 and len(paths) == 24, "display scope")
    data = {"paths": paths, "frames": frames, "decisions": report["decisions"]}
    template = (root / "pivot-alder.html.in").read_text()
    check(template.count("@@DATA@@") == 1, "single payload")
    return template.replace(
        "@@DATA@@",
        json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
