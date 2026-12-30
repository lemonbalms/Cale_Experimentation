"""Count unique affected stems, stable strict wins and exact margins after a repair."""

import json
from pathlib import Path

import numpy as np

from experiments.cale import pivot_fir as p
from experiments.cale import pivot_fir_data as d
from experiments.cale.causal_stats import check


def describe(clean, live, after):
    check(
        clean.shape == live.shape == after.shape
        and clean.ndim == 2
        and clean.shape[0] == 4
        and np.isfinite([clean, live, after]).all(),
        "paired wordings",
    )
    a, b, c = clean > 0, live > 0, after > 0
    induced = a & ~b
    return {
        "affected_stems": int(induced.any(0).sum()),
        "induced": induced.sum(1).tolist(),
        "recovered": (induced & c).sum(1).tolist(),
        "new_losses": (b & ~c).sum(1).tolist(),
        "strict_matches": int((a == c).sum()),
        "exact_margins": int((clean == after).sum()),
    }


def main(root: Path = p.ROOT):
    jobs, meta = d.load(root)
    report = json.loads((root / "pivot-fir.json").read_bytes())
    check(report["hashes"] == meta["hashes"], "source identity")
    results = {}
    for j, group in enumerate(p.PANELS):
        rows = range(8 * j + 1, 8 * j + 8, 2)

        def margin(*path, rows=rows):
            v = np.stack([d.read(jobs, i, *path)[:, 1] for i in rows])
            return d.base.margin(v, np.full((4, 96), 34))

        clean = margin("native")
        live = margin("repair", "pulse", "z0m0", "logits")
        record = {}
        for arm in p.REPAIR:
            after = margin("repair", "pulse", arm, "logits")
            item = describe(clean, live, after)
            known = report["behavior"][group + ".last"][arm]
            check(
                all(
                    sum(item[k]) == known[k]
                    for k in ("induced", "recovered", "new_losses")
                ),
                "event totals",
            )
            record[arm] = item
        results[group] = record
    return results


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False, indent=2))
