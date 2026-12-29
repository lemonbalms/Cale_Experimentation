"""Independently read both post-attention operands at the last decoder block."""

import json
from pathlib import Path

import numpy as np

from experiments.cale import causal_finalwrite as p
from experiments.cale import causal_glyph_report as base
from experiments.cale import causal_refinalwrite as rp
from experiments.cale.causal_stats import check

FROZEN = {
    280201: "c361550ea7553f7f920c2cf74851109bcf831f61c4cdb7d4cb1a930cfb6fe27d",
    280205: "9777d1c43c4d960c14e9578f38647970030b9c1a3527cd6064f19ae03225144d",
}


def geometry(rows, records, design=p):
    x = {}
    for part in records:
        for t in part["diagnostics"]:
            check(t["reduction"] and len(t["state"]) == 64, "state identity")
            for i, rid in enumerate(t["ids"]):
                x[rid] = {}
                for tag, k in (("", "base"), ("r", "via")):
                    d = t["write"][k]
                    for name in design.SPLITS:
                        value = d["direct" if name == "carry" else name + "_actual"][i]
                        check(
                            abs(value - t["edits"][tag + name]["size"][i]) < 1e-9,
                            "site",
                        )
                    for name, v in d.items():
                        check(np.isfinite(v[i]) and v[i] >= 0, "invalid norm")
                        x[rid][tag + name] = v[i]
    return [
        {
            key: float(np.mean([x[r["id"]][key] for r in rows if r["frame"] == frame]))
            for key in next(iter(x.values()))
        }
        for frame in design.FRAMES
    ]


def report(folder, m):
    return base.report(folder, m, p, FROZEN, geometry)


if __name__ == "__main__":
    import sys

    m = {"finalwrite": p, "refinalwrite": rp}[sys.argv[1]]
    print(
        json.dumps(report(Path(__file__).parent / m.NAME, m), indent=2, allow_nan=False)
    )
