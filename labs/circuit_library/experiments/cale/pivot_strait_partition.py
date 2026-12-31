"""Descriptive check of whether disjoint site effects reconstruct the joint change.

This does not change any primary test or select a site. With attention weights held
fixed, weighted sums are linear in V before rounding. Changing K also changes the
normalization, so a corresponding K identity need not hold.
"""

import json

import numpy as np

from experiments.cale import pivot_strait as p
from experiments.cale import pivot_strait_report as report
from experiments.cale.causal_stats import check


def decompose(values):
    """Compare entire changes to each partition on the same items before averaging."""
    total = values["whole"]
    out = {"whole": total, "size": abs(total)}
    for role in ("key", "value"):
        parts = [values[role + ".put." + s] for s in p.GROUPS]
        error = total - sum(parts)
        out[role + ".signed"] = error
        out[role + ".error"] = abs(error)
        out[role + ".components"] = sum(abs(x) for x in parts)
        out[role + ".endsMismatch"] = abs(
            values[role + ".put.ends"] - values[role + ".back.ends"]
        )
    # The 16 entries change one K group at a time. Check value closure for
    # each K group separately so cancellation across key rows cannot hide errors.
    out["mapError"] = sum(
        abs(
            values["key.put." + k] - sum(values["map." + k + "." + v] for v in p.GROUPS)
        )
        for k in p.GROUPS
    )
    check(
        all(x.shape == (96,) and np.isfinite(x).all() for x in out.values()),
        "partition shape",
    )
    return out


def describe(records, weights):
    check(len(records) == 16, "conditions")
    a = [decompose(v) for v in records]
    table = np.stack([np.stack([x[k] for k in a[0]], axis=-1) for x in a])
    matrix = table.reshape(2, 8, 96, -1).mean(1).reshape(192, -1)
    d = dict(zip(a[0], report.old.interval(weights, matrix).tolist(), strict=True))
    for role in ("key", "value"):
        # This is ratio of sums of magnitudes, never a mean of unstable item ratios.
        den = d["size"][1]
        d[role + ".relative"] = d[role + ".error"][1] / den if den > 0 else None
    return d


def grid(worker, i, z, stage, h):
    record = worker[i]
    if stage not in p.READS:
        return np.asarray(record["local"][h])[int(stage == "post"), :, z::2]
    y = np.asarray([record[stage][p.arm(int(h), *corner)] for corner in p.CORNERS])[
        :, z::2
    ]
    return y[:, :, 0] - y[:, :, 1]


def run(root=p.ROOT):
    doc = json.loads((root / "pivot-strait.json").read_bytes())
    jobs, meta = report.verify.load(root)
    check(all(doc[k] == v for k, v in meta.items()), "different measurements")
    rng = np.random.default_rng(p.SEED)
    weights = (
        np.hstack(
            [rng.multinomial(96, np.full(96, 1 / 96), size=p.DRAWS) for _ in range(2)]
        )
        / 192
    )
    results = []
    for c in range(3):
        by_stage = {(stage, h): [] for stage in p.STAGES for h in ("7", "6")}
        for i in range(p.CELLS):
            if p.indices(i)[1] != c:
                continue
            for z in (0, 1):
                for (stage, h), records in by_stage.items():
                    x = np.stack(
                        [grid(worker, i, z, stage, h) for worker in jobs], axis=-1
                    )
                    records.append(report.measure(x.reshape(len(p.CORNERS), 96)))
        for (stage, h), items in by_stage.items():
            summary = describe(items, weights)
            check(
                np.allclose(
                    summary["whole"],
                    doc["summary"][c][stage][h]["ci"]["whole"],
                    atol=1e-9,
                    rtol=1e-9,
                ),
                "different cohort",
            )
            results.append({"context": c, "stage": stage, "head": h, **summary})
    return report.old.stable(
        {"descriptive": True, "hashes": meta["hashes"], "groups": results}
    )


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, allow_nan=False, separators=(",", ":")))
