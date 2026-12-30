"""Descriptive dose check on the unrounded two-row endpoints.

Round FP32 scores to a shorter significand while retaining the exponent.
This emulates a numeric boundary, not a device, speedup or trained model.
Pick the lowest passing width on panel 1 and evaluate it unchanged on 2.
"""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_mango as p
from experiments.cale import pivot_mango_data as data
from experiments.cale.causal_stats import check
from experiments.cale.pivot_kiwi_report import fit

WIDTHS = tuple(range(5, 24))


def cast(x, bits):
    check(bits in WIDTHS and np.isfinite(x).all(), "finite scores and valid mantissa")
    z = x.astype(np.float32).astype(float)
    check(
        not ((np.abs(z) < np.finfo(np.float32).tiny) & (z != 0)).any(), "normal scores"
    )
    frac, power = np.frexp(z)
    return np.ldexp(np.rint(np.ldexp(frac, bits + 1)), power - bits - 1)


def change(rows):
    return (rows[..., 1, 1] - rows[..., 1, 0]) - (rows[..., 0, 1] - rows[..., 0, 0])


def dose(x):
    check(x.shape == (384, 16, 2, 2), "panel endpoints")
    native = change(x[:, 0])
    high = change(x[:, 15])
    rows = {}
    for b in WIDTHS:
        q = cast(x[:, 8], b)
        y = change(q)
        rows[str(b)] = {
            **fit(y, high),
            "rms": float(np.sqrt(np.mean((y - high) ** 2))),
            "native_equal": int((native == y).sum()),
            "score_equal": int((x[:, 0] == q).sum()),
        }
    return rows


def choose(a, b):
    # No use of panel 2 for tuning, no picking a single lucky width.
    for m in WIDTHS:
        if all(a[str(w)]["pass"] for w in WIDTHS if w >= m):
            return {
                "width": m,
                "replicated": b[str(m)]["pass"],
                "higher_also": all(b[str(w)]["pass"] for w in WIDTHS if w >= m),
            }
    return {"width": None, "replicated": None, "higher_also": None}


def main(root=p.ROOT):
    r = json.loads((root / "pivot-mango.json").read_bytes())
    check(r["spec"] == p.spec() and r["count"] == 12800, "source report")
    jobs = []
    for j in range(3):
        path = f"pivot-513/mango-{j}.json"
        buf = (root / path).read_bytes()
        check(hashlib.sha256(buf).hexdigest() == r["hashes"][path], "unmodified input")
        jobs.append(json.loads(buf)["rows"])
    cases = {}
    for g, pair in (("c116", "BD"), ("c129", "AC")):
        for arm in p.MATRICES:
            for side, c in enumerate(pair):
                panels = []
                for n in (1, 2):
                    first = p.PANELS.index(pair + str(n)) * 8 + 1
                    arrays = [
                        data.read(jobs, i, "routes", g, "runs", arm, "cube")[:, side]
                        for i in range(first, first + 8, 2)
                    ]
                    d = dose(np.concatenate(arrays))
                    key = f"{pair}{n}.{c}.last.{g}.{arm}"
                    check(
                        d["7"]["score_equal"]
                        + r["panels"][key]["endpoint_disagreements"]
                        == 1536,
                        "BF16 endpoint count",
                    )
                    panels.append(d)
                cases[f"{g}.{c}.{arm}"] = {"panels": panels, **choose(*panels)}
    return {
        "scope": "descriptive fixed mixer, last cue, matching letter pair, simulated FP32 output rounding",
        "cases": cases,
    }


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False, separators=(",", ":")))
