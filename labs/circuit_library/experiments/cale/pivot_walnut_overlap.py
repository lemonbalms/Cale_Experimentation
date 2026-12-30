"""Descriptive overlap checks. These quantities never select a direction or a trial."""

import hashlib
import json

import numpy as np

from experiments.cale import lab_plan
from experiments.cale import pivot_ribbon as calibration
from experiments.cale import pivot_walnut as p
from experiments.cale.causal_stats import check


def unit(v):
    norm = np.linalg.norm(v)
    check(norm > 0 and np.isfinite(norm), "nonzero feature")
    return v / norm


def decompose(vector, earlier, later):
    # These two unit predictions share the 2,048 output coordinates.
    x, _, y, z = np.asarray(vector, dtype=float).reshape(4, -1)
    first = unit(unit(x) + unit(y))
    second = unit(z)
    cosine = float(first @ second)
    check(abs(cosine) < 1, "noncollinear directions")
    # Project half the difference of the ORIGINAL output rows onto a second,
    # orthogonal axis. No claim about restoring an edited model follows.
    along = cosine * earlier
    residual = (later - along) / (1 - cosine**2) ** 0.5
    return {
        "cosine": cosine,
        "earlier": earlier,
        "later": later,
        "along_first": along,
        "orthogonal_coefficient": residual,
    }


KEYS = ("H_P", "H_R", "P_PT", "P_PS", "P_PU")


def sizes(items):
    h = {}
    for k in KEYS:
        g = np.array([d[k] for d in items])
        check(g.ndim == 5 and g.shape[-3:] == (4, 3, 3), "stream grams")
        h[k] = float(g[..., 0, 0].sum())
    check(min(h.values()) > 0, "pooled movement")
    return {
        "squared": h,
        "P_over_PR": h["H_P"] / (h["H_P"] + h["H_R"]),
        "S_over_T": h["P_PS"] / h["P_PT"],
        "rounding_residual": (h["P_PS"] + h["P_PU"]) / h["P_PT"] - 1,
    }


def main(root=p.ROOT):
    early = json.loads((root / "pivot-pecan.json").read_bytes())
    late = json.loads((root / "pivot-walnut.json").read_bytes())
    c = json.loads((root / "pivot-filament-calibration.json").read_bytes())
    check(
        c["digest"] == lab_plan.digest(c["vectors"]) == calibration.CALIBRATION
        and early["spec"] == p.old.spec()
        and late["spec"] == p.spec()
        and early["matrices"] == late["matrices"],
        "frozen inputs and weights",
    )
    geometry = {
        pair: decompose(
            c["vectors"][pair],
            early["readers"][pair]["before"],
            late["readers"][pair]["before"],
        )
        for pair in ("AC", "BD")
    }
    grams = []
    for j in range(3):
        name = f"pivot-537/walnut-{j}.json"
        buf = (root / name).read_bytes()
        check(hashlib.sha256(buf).hexdigest() == late["hashes"][name], "worker digest")
        rows = json.loads(buf)["rows"]
        grams.append(
            [{k: r["routes"]["cube"]["streams"][k] for k in KEYS} for r in rows]
        )
        del rows, buf
    panels = {}
    for i, key in enumerate(p.PANELS):
        for j, cue in enumerate(("first", "last")):
            panels[key + "." + cue] = sizes(
                [g[t] for g in grams for t in range(8 * i + j, 8 * (i + 1), 2)]
            )
    return {"readers": geometry, "panels": panels}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
