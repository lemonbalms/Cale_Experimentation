"""Rebuild the factorial geometry, score contrasts and witness intersections."""

import json
from pathlib import Path

from experiments.cale import causal_superpose as p
from experiments.cale import midway_audit, preflight
from experiments.cale import region_audit as r
from experiments.cale.causal_stats import check

CURRENT = ("superpose", "sumcheck")


def reconstruct(v, k):
    if k == "advantage":
        ctrl = [v["sum_" + s] - v["residual_" + s] for s in p.ROT]
        ctrl.extend(v["undo_residual_" + s] - v["undo_sum_" + s] for s in p.ROT)
        return v["sum"] - v["residual"], ctrl
    if k in p.BACK:
        return v["via"] - v[k], [v["via"] - v[k + "_" + s] for s in p.ROT]
    return v[k] - v["base"], [v[k + "_" + s] - v["base"] for s in p.ROT]


def history():
    seen = midway_audit.history()
    for key in midway_audit.CURRENT:
        r.include(seen, r.experiment(key).rows())
    check(len(seen) == 4224, "previous lists")
    return seen


def geometric_checks(folder, m, report):
    measurements = {}
    for i in range(3):
        for b in preflight.read(folder / f"part-{i}.json")["diagnostics"]:
            for j, rid in enumerate(b["ids"]):
                q = {k: v[j] for k, v in b["geometry"].items()}
                y, a, u = [q[k] for k in ("via", "sum", "residual")]
                # The cosine rule in each of the two non-orthogonal coordinates.
                check(
                    abs((a * a + y * y - u * u) / (2 * a * y) - q["alignment"]) < 1e-9
                    and abs((y * y - u * u - a * a) / (2 * a * u) - q["cross"]) < 1e-9
                    and abs(u / y - q["relative"]) < 1e-9,
                    "geometry",
                )
                check(rid not in measurements, "duplicate")
                measurements[rid] = q
    rows = m.rows()
    check(set(measurements) == {q["id"] for q in rows}, "geometry coverage")
    for k, q in report["geometry"].items():
        for j, f in enumerate(p.FRAMES):
            for e in (0, 1):
                for s in (0, 1):
                    v = [
                        measurements[t["id"]][k]
                        for t in rows
                        if (t["frame"], t["ending"], t["suffix"]) == (f, e, s)
                    ]
                    check(
                        len(v) == 48 and abs(sum(v) / 48 - q[j][e][s]) < 1e-10,
                        "cell average",
                    )


def audit(root):
    result = r.audit(root, CURRENT, p, reconstruct, history())
    for mod in CURRENT:
        m = r.experiment(mod)
        report = preflight.read(root / m.NAME / "report.json")
        geometric_checks(root / m.NAME, m, report)
        for frame, test in zip(
            result["trials"][m.NAME]["frames"], report["tests"], strict=True
        ):
            joint = set.intersection(
                *(set(frame["moves"][k]["strict"]) for k in ("via", "sum", "undo_sum"))
            )
            passed = all(
                frame["strict"][k] for k in ("all", "via", "sum", "undo_sum")
            ) and {i // 24 for i in joint} == {0, 1}
            frame["same"] = {"lists": sorted(joint), "passes": passed}
            check(frame["same"] == test["same"], "joint restoration")
    for j, t in enumerate(result["replication"]):
        t["interpret"] = all(k in t["qualified"] for k in ("all", "via"))
        t["same"] = all(
            trial["frames"][j]["same"]["passes"] for trial in result["trials"].values()
        )
    return result


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent), indent=2))
