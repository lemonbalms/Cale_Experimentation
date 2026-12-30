"""Audit held-out projection and fixed-translation transfers against native controls."""

import json

import numpy as np

from experiments.cale import pivot_filament as p
from experiments.cale import pivot_filament_fit as fit
from experiments.cale import pivot_strand_report as s
from experiments.cale.causal_stats import check


def validate(row, digest):
    check(
        set(row) == {"projection", "turns", "digest", "scores"}
        and row["digest"] == digest,
        "fitted vector",
    )
    s.coverage(row, p)
    g = s.r.base.r.numbers(row["projection"], (64, 4))
    check(
        (g[:, 0] >= g[:, 1] ** 2 - 1e-7).all()
        and (g[:, 2:] >= 0).all()
        and np.allclose(
            g[::2], g[1::2, [0, 1, 3, 2]] * [1, -1, 1, 1], rtol=0, atol=1e-8
        ),
        "projection geometry",
    )
    for k, j in (("axis", 2), ("back", 3)):
        norm = np.sqrt(np.array(row["turns"][k])[:, 0, 0])
        check((abs(norm - abs(g[:, 1])) <= g[:, j] + 1e-8).all(), "actual intervention")


def main(root=p.ROOT):
    data = fit.read(root)
    check(data == fit.fit(root), "independent calibration")
    jobs, hashes, fold = s.r.base.load(
        root,
        p,
        "filament",
        415,
        "lattice",
        lambda row, i: validate(row, data["digest"]),
        source_id=406,
    )
    out = s.analyze(jobs, p)
    for i in range(24):
        panel = p.PANELS[i // 8]
        name = ".".join((panel, *p.FRAMES[i % 8]))
        g = np.concatenate([j[i]["projection"] for j in jobs])
        out["frames"][name]["fraction"] = float((g[:, 1] ** 2).sum() / g[:, 0].sum())
        if i % 2:
            _, v = s.collect(jobs, i, p)
            for j, ch in enumerate(panel):
                x, y = (v[k]["T"][:, j] for k in ("axis", "constant"))
                out["cells"][name[:-4] + ch]["comparison"] = {
                    "axis": s.sign(x, y, p.FAMILY),
                    "constant": s.sign(y, x, p.FAMILY),
                }
                out["count"] += 2
    check(out["count"] == 3480, "415 tests")
    return {
        **out,
        "hashes": hashes,
        "fold": fold,
        "calibration": data["digest"],
        "inputs": data["hashes"],
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
