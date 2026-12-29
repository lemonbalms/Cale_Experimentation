"""Independent reconstruction of paired polar reversals and realized token geometry."""

import json
import math
from pathlib import Path

import numpy as np

from experiments.cale import bearing_audit as previous
from experiments.cale import causal_tokmix as p
from experiments.cale import preflight
from experiments.cale import region_audit as r
from experiments.cale.causal_stats import check

CURRENT = ("tokmix", "tokcheck")


def history():
    seen = previous.history()
    for k in previous.CURRENT:
        r.include(seen, r.experiment(k).rows())
    check(len(seen) == 4416, "past cohort count")
    return seen


def reconstruct(v, k):
    if k in p.FORWARD:
        return v[k] - v["base"], [v[k + "_" + s] - v["base"] for s in p.ROT]
    if k in p.BACK:
        return v["via"] - v[k], [v["via"] - v[k + "_" + s] for s in p.ROT]
    mode, end = k.split("_")
    start = "profile" if end == "angle" else "angle"

    def gain(key):
        if mode == "closer":
            return abs(v[start] - v["via"]) - abs(v[key] - v["via"])
        return v[key] - v[start]

    return gain(end), [gain("to_" + end + "_" + s) for s in p.ROT]


def raw(folder, m, report):
    ids = {t["id"]: t for t in m.rows()}
    seen = {}
    maxerr = {k: 0 for k in ("via", "sum", "turn", "angle", "profile")}
    zeros = 0
    for shard in range(3):
        data = preflight.read(folder / f"part-{shard}.json")
        for b in data["diagnostics"]:
            g = b["geometry"]
            for h, rid in enumerate(b["ids"]):
                t = ids.pop(rid)
                group = (m.FRAMES.index(t["frame"]), t["ending"], t["suffix"])
                rec = {"cosine": g["cosine"][h]}
                for k, prev in maxerr.items():
                    n, z, err = [g[k][s][h] for s in ("target", "real", "error")]
                    rec[k] = [n, z, err]
                    check(
                        len(n) == len(z) == len(err) == 24
                        and abs(math.hypot(*z) - b["edits"][k]["size"][h]) < 1e-8,
                        "token norm",
                    )
                    maxerr[k] = max(prev, max(err))
                    for x, y, e in zip(n, z, err, strict=True):
                        check(0 <= e <= 0.05 and abs(y - x) <= x * e + 1e-8, "rounding")
                v, a = rec["via"][0], rec["sum"][0]
                for i, (x, y) in enumerate(zip(v, a, strict=True)):
                    zeros += int(x == 0)
                    check(
                        (x == 0) == (y == 0)
                        and abs(x - rec["profile"][0][i]) < 1e-8
                        and abs(y - rec["angle"][0][i]) < 1e-8
                        and abs(rec["turn"][0][i] * math.hypot(*v) - x * math.hypot(*a))
                        < 1e-7,
                        "independent geometry",
                    )

                def decode(k, t=t, rid=rid, data=data):
                    logits = data["scores"][k][rid]
                    w = [logits[t["options"].index(q)] for q in t["list"]]
                    return (
                        w.index(max(w)) if w.count(max(w)) == 1 else 4,
                        w[-1] - w[0],
                    )

                ref, score = decode("via")
                for k in p.FORWARD:
                    y, z = decode(k)
                    rec["same_" + k] = int(y == ref)
                    rec["gap_" + k] = abs(z - score)
                seen.setdefault(group, []).append(rec)
    check(
        not ids
        and zeros == report["zero_tokens"]
        and maxerr == report["max_error"]
        and len(seen) == 8,
        "geometry coverage",
    )
    for (j, e, s), records in seen.items():
        check(len(records) == 48, "cell size")
        for k, q in report["geometry"].items():
            check(
                np.allclose(
                    np.mean([t[k] for t in records], axis=0),
                    q[j][e][s],
                    atol=1e-9,
                    rtol=0,
                ),
                "geometry average",
            )
        test = report["tests"][j]
        for k in p.FORWARD:
            check(
                sum(t["same_" + k] for t in records) == test["agreement"][k][e][s]
                and abs(
                    sum(t["gap_" + k] for t in records) / 48
                    - test["absolute_error"][k][e][s]
                )
                < 1e-10,
                "fidelity",
            )


def decisions(f):
    result = {}
    for k in ("angle", "profile"):
        common = [
            i for i in f["moves"][k]["strict"] if i in f["moves"]["via"]["strict"]
        ]
        restored = [i for i in common if i in f["moves"]["undo_" + k]["strict"]]
        transfer = all(f["strict"][u] for u in ("all", "via", k))
        gate = transfer and f["strict"]["turn"]
        result[k] = {
            "shared": common,
            "restored": restored,
            "transfer": transfer,
            "dominates": gate
            and f["both"]["to_" + k]
            and f["both"]["closer_" + k]
            and any(i < 24 for i in common)
            and any(i >= 24 for i in common),
            "reversible": gate
            and f["strict"]["undo_" + k]
            and any(i < 24 for i in restored)
            and any(i >= 24 for i in restored),
        }
    return result


def audit(root):
    result = r.audit(root, CURRENT, p, reconstruct, history())
    for name in CURRENT:
        m = r.experiment(name)
        report = preflight.read(root / m.NAME / "report.json")
        raw(root / m.NAME, m, report)
        for frame, test in zip(
            result["trials"][m.NAME]["frames"], report["tests"], strict=True
        ):
            frame["direct"] = decisions(frame)
            check(frame["direct"] == test["direct"], "direct and restore gates")
    for j, out in enumerate(result["replication"]):
        for tag in ("transfer", "dominates", "reversible"):
            out[tag] = [
                k
                for k in ("angle", "profile")
                if all(
                    trial["frames"][j]["direct"][k][tag]
                    for trial in result["trials"].values()
                )
            ]
    return result


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent), indent=2))
