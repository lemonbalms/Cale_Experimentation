"""Estimate a scalar center from independent right-count observations."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from experiments.cale import causal_natural as p
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

FROZEN = "9dda66d97326593946b0c45b786c45bd17c3533f3abc3298bcba5dc578ceaa94"
CENTER = "80dd2ba02427114582488fb1dbe5c02e6103beb79ea1656b3cc68e374ee18322"


def discover(out):
    check(
        preflight.read(out / "rules.json") == p.contract()
        and lab_plan.digest(p.contract()) == FROZEN,
        "wrong calibration rules",
    )
    selection = p.lock.audit(out.parent / p.axis.NAME, p.lock.SELECTION)
    rows = p.axis.fit_rows()
    data = {}
    signatures = []
    for shard in p.weight.order.SHARDS:
        block = [x for x in rows if x["block"] % 3 == int(shard)]
        path = out / f"center-{shard}.npz"
        with np.load(path, allow_pickle=False) as src:
            check(
                str(src["rows"]) == lab_plan.digest(block)
                and str(src["rules"]) == FROZEN,
                "wrong fit split",
            )
            keys = src["keys"]
            check(
                keys.shape == (len(block), 128)
                and keys.dtype == np.float32
                and np.allclose(np.linalg.norm(keys, axis=1), 1, atol=1e-6),
                "invalid keys",
            )
            data.update({r["id"]: v for r, v in zip(block, keys, strict=True)})
        signatures.append(hashlib.sha256(path.read_bytes()).hexdigest())
    result = {"rules": FROZEN, "observations": signatures}
    for lang, foreign in (("ko", "en"), ("en", "ko")):
        u = selection[foreign]["basis"][0]
        values = [
            math.asin(
                math.fsum(float(a) * b for a, b in zip(data[r["id"]], u, strict=True))
            )
            for r in rows
            if r["lang"] == lang and r["form"].endswith("_right")
        ]
        check(len(values) == 192, "unexpected sample count")
        result[lang] = {"axis": u, "center": math.fsum(values) / len(values)}
    return result


def audit(out):
    saved = preflight.read(out / "center.json")
    check(lab_plan.digest(saved) == CENTER, "changed center")
    observed = discover(out)
    for lang in ("ko", "en"):
        check(
            abs(saved[lang]["center"] - observed[lang]["center"]) < 1e-12,
            "center drift",
        )
        observed[lang]["center"] = saved[lang]["center"]
    check(saved == observed, "changed observations")
    return saved


if __name__ == "__main__":
    path = Path(__file__).with_name(p.NAME)
    saved = discover(path)
    with (path / "center.json").open("x") as f:
        print(json.dumps(saved, indent=2), file=f)
    print(lab_plan.digest(saved), saved["ko"]["center"], saved["en"]["center"])
