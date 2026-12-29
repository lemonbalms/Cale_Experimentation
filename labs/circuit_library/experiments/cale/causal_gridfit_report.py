"""Rebuild the four frozen L19 directions from three independent shard sums."""

import base64
import zlib

import numpy as np

from experiments.cale import causal_gridfit as p
from experiments.cale import causal_template_report as prior
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

FROZEN = "a5391842922fb5df3c9ab59eeaa6757de99b56e07b57b88a5c3ef624b93c4d74"


def fit(out):
    rules = p.contract()
    check(
        preflight.read(out / "rules.json") == rules
        and lab_plan.digest(rules) == FROZEN,
        "fit conditions changed",
    )
    data = p.rows()
    values = []
    for index in p.weight.order.SHARDS:
        rows = [r for r in data if r["block"] % 3 == int(index)]
        rec = preflight.read(out / f"part-{index}.json")
        check(
            rec["rules"] == FROZEN
            and rec["rows"] == lab_plan.digest(rows)
            and rec["tokens"] == p.HASHES[p.SEED]
            and rec["used"] == [r["id"] for r in rows]
            and len(rows) == 256,
            "wrong input",
        )
        a = np.stack(
            [
                np.frombuffer(
                    zlib.decompress(base64.b64decode(text, validate=True)), dtype="<f8"
                ).reshape(43, 8192)
                for text in rec["sums"]
            ]
        )
        check(
            a.shape == (4, 43, 8192)
            and np.isfinite(a).all()
            and prior.digest(a) == rec["digest"],
            "bad partial sums",
        )
        values.append(a)
    check(len(values) == 3, "incomplete capture")
    return np.stack(values).sum(0) / 96


def scaled(d):
    size = (d * d).sum((1, 2))
    check(
        d.shape[0] == 4 and np.isfinite(size).all() and (size > 0).all(),
        "empty direction",
    )
    return d * np.sqrt(size.mean() / size)[:, None, None]


def report(out):
    raw = fit(out)
    equal = scaled(raw)
    m = raw.reshape(4, -1)
    n = np.sqrt((m * m).sum(1))
    gram = (m / n[:, None]) @ (m / n[:, None]).T
    return {
        "rules": FROZEN,
        "keys": list(p.KEYS),
        "pairs_per_key": 96,
        "shape": list(raw.shape),
        "digest": prior.digest(raw),
        "norms": n.round(8).tolist(),
        "rms": round(float(np.sqrt(np.mean(n * n))), 8),
        "cosines": gram.round(8).tolist(),
        "equal_norms": np.sqrt((equal * equal).sum((1, 2))).round(8).tolist(),
    }


if __name__ == "__main__":
    prior.cli.main(p.NAME, report)
