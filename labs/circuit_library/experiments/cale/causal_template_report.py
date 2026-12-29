"""Reconstruct a single average donor contrast from three deterministic sums."""

import base64
import hashlib
import zlib

import numpy as np

from experiments.cale import causal_project_report as cli
from experiments.cale import causal_template as p
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

FROZEN = "1b629b5c126e81305d21b22d8addf76f8fe0dbb6504591bb0286d8f3ee5045b8"


def pack(x):
    check(x.ndim == 2 and len(x) == 43 and np.isfinite(x).all(), "invalid template")
    return base64.b64encode(zlib.compress(x.astype("<f8").tobytes())).decode("ascii")


def digest(x):
    return hashlib.sha256(x.astype("<f8").tobytes()).hexdigest()


def fit(out):
    check(
        preflight.read(out / "rules.json") == p.contract()
        and lab_plan.digest(p.contract()) == FROZEN,
        "changed fit",
    )
    data = p.rows()
    values = []
    for index in p.weight.order.SHARDS:
        rows = [r for r in data if r["block"] % 3 == int(index)]
        rec = preflight.read(out / f"part-{index}.json")
        expected = [r["id"] for r in rows if r["k"] == 1 and not r["left"]]
        check(
            rec["rules"] == FROZEN
            and rec["rows"] == lab_plan.digest(rows)
            and rec["used"] == expected
            and len(expected) == 64,
            "bad discovery input",
        )
        v = np.frombuffer(
            zlib.decompress(base64.b64decode(rec["sum"], validate=True)), dtype="<f8"
        ).reshape(43, -1)
        check(np.isfinite(v).all() and rec["digest"] == digest(v), "invalid sum")
        values.append(v)
    mean = np.stack(values).sum(0) / 96
    check(len(values) == 3 and np.isfinite(mean).all() and np.any(mean), "empty mean")
    return mean


def report(out):
    v = fit(out)
    return {
        "rules": FROZEN,
        "shape": list(v.shape),
        "pairs": 96,
        "digest": digest(v),
        "energy": float(np.sum(v * v)),
    }


if __name__ == "__main__":
    cli.main(p.NAME, report)
