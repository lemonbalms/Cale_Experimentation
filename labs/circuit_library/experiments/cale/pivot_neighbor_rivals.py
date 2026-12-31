"""Post hoc diagnostic of the winning rival, including interior letters and ties."""

import json

import numpy as np

from experiments.cale import pivot_neighbor as p
from experiments.cale import pivot_neighbor_report as report
from experiments.cale import pivot_neighbor_verify as verify
from experiments.cale.causal_stats import check


def join(rows, field, size):
    a = np.asarray([[r[field] for r in job["rows"]] for job in rows])
    if field == "extraIds":
        a = a[:, :, None]
    check(
        a.shape == (3, 24, 1 if field == "extraIds" else len(p.PATHS), 64, size),
        "field",
    )
    return (
        a.reshape(3, 2, 3, 2, 2, -1, 32, 2, size)
        .transpose(5, 1, 6, 0, 2, 4, 7, 3, 8)
        .reshape(-1, 192, 3, 2, 2, 2, size)[:, :, [0, 2]]
    )


def movement(margins):
    # Same rival on both sides. Zero means no reduction in squared distance.
    goal = margins[0, ..., ::-1]
    energy = ((goal - margins[0]) ** 2).sum()
    if energy == 0:
        return [None] * len(margins)
    return (
        1 - ((margins - goal) ** 2).reshape(len(margins), -1).sum(1) / energy
    ).tolist()


def compare(scores, extra, ids, cases):
    check(
        np.array_equal(ids[..., 0, :6], ids[..., 1, :6])
        and np.array_equal(ids[..., 0, 6:], ids[..., 1, 6:][..., ::-1]),
        "same rivals",
    )
    check(
        np.array_equal(scores[:, :, :, 0, ..., 0], extra[:, :, :, 0, ..., 0])
        and np.array_equal(scores[:, :, :, 1, ..., 0], extra[:, :, :, 1, ..., 5]),
        "cue",
    )
    metrics = {}
    for j in range(1, 6):
        key = f"inward{j}"
        candidate = extra[..., j].copy()
        candidate[:, :, :, 1] = extra[:, :, :, 1, ..., 5 - j]
        metrics[key] = scores[..., 0] - candidate
    check(
        np.array_equal(metrics["inward1"], scores[..., 0] - scores[..., 1])
        and np.array_equal(metrics["inward5"], scores[..., 0] - scores[..., 2]),
        "endpoints",
    )
    for w in (0, 1):
        other = extra[..., 6 + w].copy()
        other[..., 1] = extra[..., 1, 7 - w]
        metrics[("list", "sequence")[w]] = scores[..., 0] - other
    competition = scores[..., 0] - np.where(
        scores[..., 0] == scores[..., 5], scores[..., 6], scores[..., 5]
    )
    check(np.array_equal(competition > 0, report.wins(scores)), "runner")
    metrics["bestOther"] = competition
    summary = {
        k: dict(zip(p.PATHS, movement(x), strict=True)) for k, x in metrics.items()
    }
    output = []
    for case in cases:
        s, b, q, z = case["indices"]
        key = (s, b // 2, q, z)
        check(
            "".join(chr(int(t) + 33) for t in ids[key][0, :6]) == case["letters"],
            "case identity",
        )
        losing = case["arms"]["native"]["strict"].index(False)
        alt = int(ids[key][losing, 6])
        unique = case["arms"]["native"]["unique"][losing]
        fixed = metrics[("list", "sequence")[losing]][(slice(None), *key)]
        check(fixed[0, losing] == competition[(0, *key, losing)], "losing side")
        check(int(scores[(0, *key, losing, 3)]) == alt or not unique, "top opponent")
        output.append(
            {
                "indices": case["indices"],
                "rival": alt,
                "unique": unique,
                "gap": dict(zip(p.PATHS, fixed.tolist(), strict=True)),
            }
        )
    return {"descriptive": summary, "cases": output}


def context(root, ctx):
    jobs = []
    for j in range(3):
        name = f"trace-{j}.json"
        raw = (root / f"pivot-{706 + ctx['context']}" / name).read_bytes()
        check(verify.old.sha(raw) == ctx["sources"]["hashes"][name], "verified scores")
        jobs.append(json.loads(raw))
    scores, extra, ids = (
        join(jobs, "scores", 9),
        join(jobs, "competitors", 8),
        join(jobs, "extraIds", 8)[0],
    )
    out = compare(scores, extra, ids, ctx["examples"])
    for key, m in (("inward1", "near"), ("inward5", "far")):
        for label, value in out["descriptive"][key].items():
            ref = ctx["main"]["arms"][label][m]["transfer"]["value"]
            check(np.isclose(value, ref, rtol=1e-8, atol=1e-10), "paired movement")
    return out


if __name__ == "__main__":
    raw = (p.ROOT / "pivot-neighbor.json").read_bytes()
    out = {
        "source": verify.old.sha(raw),
        "contexts": [context(p.ROOT, c) for c in json.loads(raw)["contexts"]],
    }
    report.write(p.ROOT / "pivot-neighbor-rivals.json", out)
