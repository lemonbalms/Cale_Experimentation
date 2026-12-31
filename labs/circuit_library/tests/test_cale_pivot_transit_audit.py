"""Recompute the 60 planned signs in raw job order, bypassing the summary code."""

import json
import runpy
from math import isclose
from pathlib import Path

import numpy as np
import pytest

from experiments.cale import pivot_transit as p

verify_sign = runpy.run_path(
    str(Path(__file__).with_name("test_cale_pivot_neighbor_audit.py"))
)["verify_sign"]


def check_energy(y, position):
    # Explicit squared distance for every recipient to its opposite prompt.
    src = y[0, :, 0] - y[0, :, position]
    desired = src[::-1]
    residual = y[:, :, 0] - y[:, :, position] - desired
    power = sum((v - d) ** 2 for v, d in zip(src, desired, strict=True))
    return power, power - (residual * residual).sum(1)


def test_distance_includes_movement_away_from_the_donor():
    y = np.zeros((4, 2, 9))
    y[:, :, 0] = [[3, 1], [1, 3], [2, 2], [5, -1]]
    power, e = check_energy(y, 1)
    assert power == 8 and e.tolist() == [0, 8, 6, -24]


def recount(root):
    out = json.loads((root / "pivot-transit.json").read_bytes())
    names = out["arms"]
    assert names == list(p.ARMS)
    tensor = np.zeros((2, 2, len(names), 192))
    energy = np.zeros((2, 2))
    wins = np.zeros((2, len(names)), int)
    reversals = np.zeros_like(wins)
    hits = np.zeros_like(wins)
    controls = np.zeros_like(wins)
    for j in range(3):
        rows = json.loads((root / f"pivot-710/chain-{j}.json").read_bytes())["rows"]
        for ctx, b, c, q in np.ndindex(2, 2, 2, 2):
            i = 16 * ctx + 8 * b + 4 * c + q
            for col in range(64):
                y = np.array(
                    [[v[col] for v in rows[n]["scores"]] for n in (i, i + 2)]
                ).transpose(1, 0, 2)
                target = rows[i]["ids"][col][0]
                ok = (y[:, :, 3] == target) & (y[:, :, 5] > y[:, :, 6])
                wins[ctx] += ok.sum(1)
                flip = (ok[0, 0] != ok[0, 1]) & (ok != ok[0]).all(1)
                reversals[ctx] += flip
                if flip[1]:
                    hits[ctx] += flip
                    for l, label in enumerate(names):
                        if label.endswith(".only"):
                            controls[ctx, l] += int(flip[l] and not flip[l + 1])
                s = 96 * b + 3 * (col // 2) + j
                for metric in range(2):
                    e, val = check_energy(y, metric + 1)
                    energy[ctx, metric] += e
                    tensor[ctx, metric, :, s] += val
    checks = 0
    for ctx, summary in enumerate(out["contexts"]):
        for l, k in enumerate(names):
            a = summary["decisions"][k]
            assert (a["won"], a["reverse"], a["shared"]) == (
                wins[ctx, l],
                reversals[ctx, l],
                hits[ctx, l],
            )
            if k.endswith(".only"):
                assert a["both"] == controls[ctx, l]
        for z, metric in enumerate(("near", "far")):
            values = summary[metric]
            x = dict(zip(names, tensor[ctx, z], strict=True))
            for k, v in x.items():
                assert isclose(
                    sum(v) / energy[ctx, z], values["values"][k]["value"], abs_tol=1e-9
                )
            l = x["late"]
            a = x["early0.only"]
            b = x["early0.38.only"]
            for key, u, v in (
                ("source", l, 0),
                ("only", a + a, l),
                ("block", l, 2 * x["early0.closed"]),
                ("onlyMore", a, x["early0.closed"]),
                ("read", 2 * x["late.38.only"], l),
                ("readBlock", l, 2 * x["late.38.closed"]),
                ("send", b + b, a),
                ("interrupt", a, 2 * x["early0.38.closed"]),
                ("sendMore", b, x["early0.38.closed"]),
                ("over37", b, x["early0.37.only"]),
                ("overOther", b, x["early1.38.only"]),
                ("overFinal", b, x["final0.38.only"]),
                ("overEarlier", a, x["final0.only"]),
                ("overFull", b + b, l),
                ("overMarker", l, x["markers"]),
            ):
                verify_sign(u - v, values["tests"][key])
                checks += 1
            passed = {k for k, t in values["tests"].items() if t["pass"]}
            assert values["serial"] == (
                summary["eligible"] and len(passed - {"overFull", "overMarker"}) == 13
            )
            assert values["dominant"] == (summary["eligible"] and len(passed) == 15)
    return checks


def test_serial_route_is_reproducible_from_raw_shards():
    if not (p.ROOT / "pivot-transit.json").exists():
        pytest.skip("private run absent")
    assert recount(p.ROOT) == 60
