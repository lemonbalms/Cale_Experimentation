"""Read disjoint calibration traces without inspecting any behavioral scores."""

import base64
import math

import numpy as np

from experiments.cale import causal_offset as p
from experiments.cale import causal_project_report as project
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

FROZEN = "53122f1ae840fa15454ffba5aca4e4a33f97e2fafb0cc6c70a63776c50b895f9"


def load(out):
    rows = p.rows()
    rules = p.contract()
    check(
        preflight.read(out / "rules.json") == rules
        and lab_plan.digest(rules) == FROZEN,
        "calibration mismatch",
    )
    heads = p.weight.subsets(
        preflight.read(out.parent / p.weight.heads.NAME / "selection.json")
    )
    matrices = {}
    hashes = []
    for i in p.weight.order.SHARDS:
        d = preflight.read(out / f"part-{i}.json")
        batch = [r for r in rows if r["block"] % 3 == int(i)]
        check(
            d["rules"] == FROZEN
            and d["rows"] == lab_plan.digest(batch)
            and d["heads"] == heads,
            "unrelated traces",
        )
        x = np.frombuffer(
            base64.b64decode(d["f32"], validate=True), dtype="<f4"
        ).reshape(len(batch), 4, 256)
        check(
            np.isfinite(x).all() and (np.linalg.norm(x, axis=2) > 0).all(),
            "missing signals",
        )
        matrices.update(zip([r["id"] for r in batch], x, strict=True))
        hashes.append(lab_plan.digest(d))
    return rows, matrices, hashes


def cells(rows, lang, style):
    batch = [r for r in rows if r["lang"] == lang and r["style"] == style]
    check(
        [(r["block"], r["panel"], r["reverse"], r["k"]) for r in batch]
        == [
            (i, i // 24, bool(j), k)
            for i in range(48)
            for j in range(2)
            for k in (1, 2)
        ],
        "unordered grid",
    )
    for i in range(0, len(batch), 4):
        a, b, c, d = batch[i : i + 4]
        check(
            a["options"] == b["options"] == c["options"] == d["options"]
            and a["list"] == b["list"]
            and a["list"][:2] + a["list"][2:][::-1] == c["list"] == d["list"]
            and a["slot"] == d["slot"] != b["slot"] == c["slot"],
            "bad counterbalance",
        )
    return batch


def gap(batch, states):
    """Contrast in source-role coordinates, even for the second query."""
    x = np.asarray([states[r["id"]] for r in batch])
    check(x.shape == (192, 4) and np.isfinite(x).all(), "incomplete observations")
    i = np.arange(len(batch))
    sites = np.array([[r["options"].index(v) for v in r["list"][-2:]] for r in batch])
    return (x[i, sites[:, 1]] - x[i, sites[:, 0]]).reshape(48, 2, 2)


def split(x):
    # Rows are lists, axes within each list are source order and queried end rank.
    check(x.shape == (48, 2, 2), "unpaired contrasts")
    levels = x.mean(2)
    response = (x[:, :, 0] - x[:, :, 1]) / 2
    return {
        "role": levels.mean(1),
        "fixed": (levels[:, 0] - levels[:, 1]) / 2,
        "rank": response.mean(1),
        "interaction": (response[:, 0] - response[:, 1]) / 2,
    }


def report(out):
    rows, values, hashes = load(out)
    basis = p.project.locked(out.parent)
    record = {"rules": FROZEN, "traces": hashes}
    for g, other in (("ko", "en"), ("en", "ko")):
        axis = basis[other]["basis"][0]
        # Freeze the same calibration regardless of the BLAS backend.
        z = {
            r["id"]: [
                math.fsum(float(a) * b for a, b in zip(v, axis, strict=True))
                for v in values[r["id"]]
            ]
            for r in rows
            if r["lang"] == g
        }
        record[g] = {}
        for style in p.STYLES:
            batch = cells(rows, g, style)
            decomposition = split(gap(batch, z))
            record[g][style] = {
                k: [math.fsum(x) / len(x) for x in np.split(v, 2)]
                for k, v in decomposition.items()
            }
    return record


if __name__ == "__main__":
    project.main(p.NAME, report)
