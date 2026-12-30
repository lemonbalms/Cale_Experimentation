"""Post hoc paired counts for natural last-letter recovery. No new sign tests."""

import json

import numpy as np

from experiments.cale import pivot_pine as p
from experiments.cale import pivot_pine_data as d
from experiments.cale.causal_stats import check


def describe(native, source, final, mlp, both):
    arrays = np.stack((native, source, final, mlp, both))
    check(
        arrays.ndim == 3 and arrays.shape[1] == 4 and np.isfinite(arrays).all(),
        "wording rows",
    )
    original, start, a, b, c = arrays > 0
    lost = original & ~start
    together = c & ~a & ~b & lost
    missing = lost & ~c
    return {
        "lost": int(lost.sum()),
        "recovered": int((lost & c).sum()),
        "joint_only": int(together.sum()),
        "distinct_lists": int(together.any(0).sum()),
        "all_wordings": int(together.all(0).sum()),
        "final_without_joint": int((lost & a & ~c).sum()),
        "mlp_without_joint": int((lost & b & ~c).sum()),
        "still_wrong": int(missing.sum()),
        "missed_all_wordings": int(missing.all(0).sum()),
    }


def main(root=p.ROOT):
    jobs, meta = d.load(root)
    report = json.loads((root / "pivot-pine.json").read_bytes())
    check(meta["hashes"] == report["hashes"], "worker identity")
    results = {}
    for i, panel in enumerate(p.PANELS):
        for j, letter in enumerate("AC"):
            tag = f"{panel}.natural.{letter}.last"
            target = np.full(96, 32 + 2 * j)

            def read(*path, i=i, j=j, target=target):
                return np.stack(
                    [
                        d.margin(d.read(jobs, k, *path)[:, j], target)
                        for k in range(i * 8 + 1, i * 8 + 8, 2)
                    ]
                )

            clean = read("native")
            base = read("probes", "natural", "damaged")
            values = []
            for role in p.BRANCHES:
                margin = read(
                    "probes", "natural", "restore", "axis", "paths", role, "output"
                )
                rec = report["behavior"][tag]["arms"][f"restore.axis.{role}"]
                check(
                    rec["after"] == int((margin > 0).sum())
                    and rec["recovered"]
                    == int(((clean > 0) & (base <= 0) & (margin > 0)).sum()),
                    "recovery counts",
                )
                values.append(margin)
            results[tag] = describe(clean, base, *values)
    return results


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
