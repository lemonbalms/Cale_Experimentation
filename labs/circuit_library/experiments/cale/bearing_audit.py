"""Reconstruct the 48 paired tests, including fidelity and rounded lengths."""

import json
import math
from pathlib import Path

import numpy as np

from experiments.cale import causal_bearing as p
from experiments.cale import preflight, superpose_audit
from experiments.cale import region_audit as r
from experiments.cale.causal_stats import check

CURRENT = ("bearing", "bearcheck")


def history():
    seen = superpose_audit.history()
    for key in superpose_audit.CURRENT:
        r.include(seen, r.experiment(key).rows())
    check(len(seen) == 4320, "previous lists")
    return seen


def reconstruct(v, k):
    if k in p.FORWARD:
        return v[k] - v["base"], [v[k + "_" + rot] - v["base"] for rot in p.ROT]
    if k == "along_over_across":
        return v["along"] - v["across"], [
            v["along_" + rot] - v["across_" + rot] for rot in p.ROT
        ]
    mode, dest = k.split("_")
    check(mode in ("closer", "to") and dest in ("turn", "resize"), "contrast")
    start = "resize" if dest == "turn" else "turn"

    def gain(key):
        if mode == "closer":
            return abs(v[start] - v["via"]) - abs(v[key] - v["via"])
        return v[key] - v[start]

    return gain(dest), [gain("to_" + dest + "_" + rot) for rot in p.ROT]


def inspect_raw(folder, m, report):
    rows = {q["id"]: q for q in m.rows()}
    bins = {}
    mismatch = {"turn": 0.0, "resize": 0.0}
    for part in range(3):
        raw = preflight.read(folder / f"part-{part}.json")
        for batch in raw["diagnostics"]:
            g = batch["geometry"]
            for n, rid in enumerate(batch["ids"]):
                row = rows.pop(rid)
                cell = (m.FRAMES.index(row["frame"]), row["ending"], row["suffix"])
                group = bins.setdefault(cell, [])
                cos = g["cosine"][n]
                record = {"cosine": cos}
                for k in ("via", "sum", "turn", "resize", "along", "across"):
                    target, error, tokens = [
                        g[k][label][n] for label in ("target", "error", "tokens")
                    ]
                    actual = math.hypot(*tokens)
                    check(
                        len(tokens) == 24
                        and abs(actual - batch["edits"][k]["size"][n]) < 1e-7
                        and abs(actual / target - 1) <= error + 1e-8,
                        "token displacements",
                    )
                    record[k] = [target, error, actual, *tokens]
                for k, ref in (("turn", "sum"), ("resize", "via")):
                    check(abs(record[k][0] - record[ref][0]) < 1e-7, "norm target")
                    mismatch[k] = max(
                        mismatch[k], abs(record[k][2] / record[ref][2] - 1)
                    )
                check(
                    abs(record["along"][0] / record["via"][0] - abs(cos)) < 1e-9
                    and abs((record["across"][0] / record["via"][0]) ** 2 + cos**2 - 1)
                    < 1e-9,
                    "projection lengths",
                )

                # Recover physical position and logit gap without using the report decoder.
                def outcome(k, rid=rid, row=row, raw=raw):
                    logits = raw["scores"][k][rid]
                    v = [logits[row["options"].index(t)] for t in row["list"]]
                    return v.index(max(v)) if v.count(max(v)) == 1 else 4, v[-1] - v[0]

                w0, z0 = outcome("via")
                for k in p.FORWARD:
                    w, z = outcome(k)
                    record["answer_" + k] = int(w0 == w)
                    record["error_" + k] = abs(z - z0)
                group.append(record)
    check(not rows and len(bins) == 8, "missing cells")
    for k, value in mismatch.items():
        check(abs(value - report["max_length_mismatch"][k]) < 1e-10, "length mismatch")
    for (j, e, s), group in bins.items():
        check(len(group) == 48, "coverage")
        for k, meta in report["geometry"].items():
            check(
                np.allclose(
                    np.mean([v[k] for v in group], axis=0),
                    meta[j][e][s],
                    rtol=0,
                    atol=1e-8,
                ),
                "geometry",
            )
        t = report["tests"][j]
        for k in p.FORWARD:
            check(
                sum(v["answer_" + k] for v in group) == t["agreement"][k][e][s]
                and abs(
                    sum(v["error_" + k] for v in group) / 48
                    - t["absolute_error"][k][e][s]
                )
                < 1e-10,
                "fidelity",
            )


def audit(root):
    result = r.audit(root, CURRENT, p, reconstruct, history())
    for name in CURRENT:
        m = r.experiment(name)
        report = preflight.read(root / m.NAME / "report.json")
        inspect_raw(root / m.NAME, m, report)
        for f, t in zip(
            result["trials"][m.NAME]["frames"], report["tests"], strict=True
        ):
            f["direct"] = {}
            for k in ("turn", "resize"):
                shared = sorted(
                    set(f["moves"]["via"]["strict"]) & set(f["moves"][k]["strict"])
                )
                passed = (
                    all(f["strict"][v] for v in ("via", "all", k))
                    and f["both"]["to_" + k]
                    and f["both"]["closer_" + k]
                    and {i // 24 for i in shared} == {0, 1}
                )
                f["direct"][k] = {"shared": shared, "dominates": passed}
            check(f["direct"] == t["direct"], "direct gate")
    for j, out in enumerate(result["replication"]):
        out["anchors"] = {"via", "all"} <= set(out["strict"])
        out["dominant"] = [
            k
            for k in ("turn", "resize")
            if all(
                trial["frames"][j]["direct"][k]["dominates"]
                for trial in result["trials"].values()
            )
        ]
    return result


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent), indent=2))
