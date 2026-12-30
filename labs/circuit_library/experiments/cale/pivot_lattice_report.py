"""Apply the identical chord gates and audit the three displacement controls."""

import json

from experiments.cale import pivot_chord_report as prior
from experiments.cale import pivot_lattice as p
from experiments.cale.causal_stats import check


def diagnostics(rows):
    out = {}
    for k in ("matrix_control", "fixed_control", "geometry"):
        records = [x[k] for x in rows]
        check(
            len(records) == 3
            and all(set(a) == set(p.prev.prev.MODES) for a in records),
            "both assignments",
        )
        matched = [prior.hinge.matched(m) for a in records for m in a.values()]
        out[k] = {"pass": all(matched), "passed": sum(matched), "measurements": records}
    return out


def main(root=p.ROOT):
    d = prior.replay(root, p, "lattice", 406, diagnostics)
    check(
        all(
            v["matched"] == v["diagnostics"]["geometry"]["pass"]
            for v in d["frames"].values()
        ),
        "scored control",
    )
    return d


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
