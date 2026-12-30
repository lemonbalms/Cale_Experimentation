"""Descriptive reconciliation of ties, matched path effects and strict wins."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_cress as p
from experiments.cale.causal_stats import check


def transitions(before, after):
    def tag(x):
        # Rank indices can break ties arbitrarily. Count ties before checking hits.
        return np.where(x[:, 7] == x[:, 8], 1, np.where(x[:, 4] == x[:, 7], 0, 2))

    return np.bincount(3 * tag(before) + tag(after), minlength=9).reshape(3, 3)


def path(rows):
    out = {}
    for name in ["full", *p.PATHS]:
        values = np.array([r["means"][name] for r in rows])[:, [4, 1]]
        out[name] = {"up_gap": values.mean(0).tolist()}
        if name == "full":
            reference = values
            continue
        e = np.sum([r["energy"][name] for r in rows], 0)
        out[name].update(
            projected_fraction=float(e[1] / e[0]),
            off_axis_after_rounding=float(e[4] / e[3]),
        )
        if (reference > 0).all():
            out[name].update(
                min_cell_ratio=(values / reference).min(0).tolist(),
                max_cell_ratio=(values / reference).max(0).tolist(),
                ratio_of_means=(values.mean(0) / reference.mean(0)).tolist(),
            )
    return out


def report(root=p.ROOT):
    d = json.loads((root / "pivot-cress.json").read_bytes())
    jobs = []
    for j in range(3):
        f = f"pivot-597/cress-{j}.json"
        data = (root / f).read_bytes()
        check(hashlib.sha256(data).hexdigest() == d["hashes"][f], "replay")
        jobs.append(json.loads(data)["rows"])
    result = {"order": ["strict", "tie", "wrong"], "codes": {}, "path": {}}
    for c, codes in enumerate(p.CODES):
        for z, code in enumerate(codes):
            rows = [job[i] for job in jobs for i in range(24) if i // 4 % 3 == c]
            a = np.concatenate([r["baseline"][z::2] for r in rows])
            b = np.concatenate([r["arms"]["up"][z::2] for r in rows])
            matrix = transitions(a, b)
            cells = [
                v[str(z)]
                for k, v in d["frames"].items()
                if k.split(".")[1] == p.CONTEXTS[c]
            ]
            check(
                matrix.sum() == 768
                and matrix[0].sum() == sum(sum(x["wins"]) for x in cells)
                and matrix[1].sum() == sum(x["reader"]["ties"] for x in cells)
                and np.array_equal(
                    [matrix[0, 1:].sum(), matrix[1:, 0].sum()],
                    np.sum([x["moves"]["up"] for x in cells], 0),
                )
                and matrix[:, 0].sum() - matrix[0].sum() == d["by_code"][code],
                "paired counts",
            )
            result["codes"][code] = matrix.tolist()
    for panel in ("1", "2", "all"):
        rows = [
            r
            for k, frames in d["frames"].items()
            if k.split(".")[1] == "change" and panel in (k[0], "all")
            for r in frames.values()
        ]
        result["path"][panel] = path(rows)
    result["total"] = np.sum(list(result["codes"].values()), 0).tolist()
    return result


if __name__ == "__main__":
    print(json.dumps(report(), allow_nan=False))
