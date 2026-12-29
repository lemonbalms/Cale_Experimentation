"""Verify single-token readout interventions from raw scores and per-site norms."""

import json
import math
from pathlib import Path

import numpy as np

from experiments.cale import causal_arrival as p
from experiments.cale import preflight
from experiments.cale import region_audit as r
from experiments.cale import tokmix_audit as prev
from experiments.cale.causal_stats import check

CURRENT = ("arrival", "rearrival")


def history():
    seen = prev.history()
    for k in prev.CURRENT:
        r.include(seen, r.experiment(k).rows())
    check(len(seen) == 4512, "past cohort count")
    return seen


def reconstruct(v, k):
    if k in p.FORWARD:
        return v[k] - v["base"], [v[k + "_" + s] - v["base"] for s in p.ROT]
    if k in p.BACK:
        return v["via"] - v[k], [v["via"] - v[k + "_" + s] for s in p.ROT]
    head = k[:3] if k.startswith("cut") else k[:4]
    late, early = k[len(head) :].split("_vs_")
    u, t = (early, late) if head == "cut" else (late, early)
    return v[head + u] - v[head + t], [
        v[head + u + "_" + s] - v[head + t + "_" + s] for s in p.ROT
    ]


def verify_trace(folder, m, report):
    table = {
        q["id"]: (p.FRAMES.index(q["frame"]), q["ending"], q["suffix"])
        for q in m.rows()
    }
    sums = np.zeros((2, 2, 2, 3, 4))
    count = np.zeros((2, 2, 2))
    for shard in range(3):
        part = preflight.read(folder / f"part-{shard}.json")
        z = part["scores"]
        for b in part["diagnostics"]:
            for i, rid in enumerate(b["ids"]):
                pos = table.pop(rid)
                count[pos] += 1
                for n, layer in enumerate(("23", "31", "38")):
                    step = b["trace"][layer]
                    vals = [
                        step[group][i]
                        for group in ("options", "instructions", "last", "total")
                    ]
                    check(abs(math.hypot(*vals[:3]) - vals[3]) < 1e-7, "norm identity")
                    for k in ("last", "cut"):
                        check(
                            abs(vals[2] - b["edits"][k + layer]["size"][i]) < 1e-8,
                            "transmission length",
                        )
                    check(z["open" + layer][rid] == z["via"][rid], "reopen failed")
                    sums[pos + (n,)] += np.array(vals)
    check(
        not table
        and (count == 48).all()
        and np.allclose(sums / 48, report["mean_norms"], rtol=0, atol=1e-9),
        "trace averages",
    )


def routes(frame):
    result = {}
    for n in ("23", "31", "38"):
        keys = ("via", "last" + n, "cut" + n)
        common = [
            i for i in range(48) if all(i in frame["moves"][k]["strict"] for k in keys)
        ]
        whole = [i for i in common if i in frame["moves"]["all"]["strict"]]
        passed = (
            all(frame["strict"][k] for k in ("all", *keys))
            and any(i < 24 for i in common)
            and any(i >= 24 for i in common)
        )
        result[n] = {
            "shared": common,
            "whole": whole,
            "passes": passed,
            "full": passed
            and any(i < 24 for i in whole)
            and any(i >= 24 for i in whole),
        }
    return result


def audit(root):
    result = r.audit(root, CURRENT, p, reconstruct, history())
    for name in CURRENT:
        m = r.experiment(name)
        report = preflight.read(root / m.NAME / "report.json")
        verify_trace(root / m.NAME, m, report)
        for frame, test in zip(
            result["trials"][m.NAME]["frames"], report["tests"], strict=True
        ):
            frame["routes"] = routes(frame)
            frame["increases"] = [
                s
                for s in ("31_vs_23", "38_vs_31")
                if frame["strict"]["via"]
                and frame["strict"]["all"]
                and frame["both"]["last" + s]
                and frame["both"]["cut" + s]
            ]
            check(
                frame["routes"] == test["routes"]
                and frame["increases"] == test["increases"],
                "routing criteria",
            )
    for j, out in enumerate(result["replication"]):
        trials = [d["frames"][j] for d in result["trials"].values()]
        for k in ("passes", "full"):
            out[k] = [
                n for n in ("23", "31", "38") if all(t["routes"][n][k] for t in trials)
            ]
        out["increases"] = [
            s for s in trials[0]["increases"] if s in trials[1]["increases"]
        ]
    return result


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent), indent=2))
