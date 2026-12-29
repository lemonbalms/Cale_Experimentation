"""Verify the L19 to L21 choice route, including shared-item recovery."""

import json
from pathlib import Path

from experiments.cale import causal_midway as p
from experiments.cale import preflight
from experiments.cale import region_audit as regions
from experiments.cale.causal_stats import check

CURRENT = ("midway", "midcheck")


def reconstruct(v, k):
    if k == "cut":
        start = "all"
    elif k in ("drop_list", "drop_options"):
        start = "via"
    else:
        check(k in ("all", "via", "via_list", "via_options"), "unknown intervention")
        start = "base"
    d = [
        (v[k + s] - v[start]) * (1 if start == "base" else -1)
        for s in ("", "_rot1", "_rot2")
    ]
    return d[0], d[1:]


def history():
    seen = regions.history()
    for name in regions.CURRENT:
        regions.include(seen, regions.experiment(name).rows())
    check(len(seen) == 4128, "previous groups")
    return seen


def route(frame):
    keys = ("all", "via", "cut")
    shared = set.intersection(*(set(frame["moves"][k]["strict"]) for k in keys))
    ok = all(frame["both"][k] for k in keys) and {i // 24 for i in shared} == {0, 1}
    return {"lists": sorted(shared), "passes": ok}


def audit(root):
    result = regions.audit(root, CURRENT, p, reconstruct, history())
    for name, r in result["trials"].items():
        report = preflight.read(root / name / "report.json")
        for frame, original in zip(r["frames"], report["tests"], strict=True):
            cross = route(frame)
            cond = [
                k
                for k in ("drop_list", "drop_options")
                if "via" in frame["qualified"]
                and frame["score"][k]
                and frame["winner"][k]
            ]
            check(
                original["route"] == cross and original["conditional"] == cond,
                "causal claim",
            )
            frame.update(route=cross, conditional=cond)
    for j, summary in enumerate(result["replication"]):
        frames = [t["frames"][j] for t in result["trials"].values()]
        summary["route"] = all(f["route"]["passes"] for f in frames)
        summary["conditional"] = [
            k
            for k in ("drop_list", "drop_options")
            if all(k in f["conditional"] for f in frames)
        ]
    return result


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent), indent=2))
