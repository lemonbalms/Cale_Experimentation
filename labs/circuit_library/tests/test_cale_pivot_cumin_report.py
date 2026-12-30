"""Synthetic checks for causal crossings and quantized P corrections."""

import numpy as np
import pytest
from test_cale_pivot_cumin_audit import audit, direct

from experiments.cale import pivot_cumin_report as r

p = r.p


def synthetic(job, panel=0, last=True):
    words = [
        w for pair in p.pairs()[96 * panel + job : 96 * (panel + 1) : 3] for w in pair
    ]

    def score(shift):
        result = []
        for w in words:
            i = ord(w[-1]) - 65
            z = [-3] * 4
            z[i] = 9
            z[i ^ 2] = shift
            first = ord(w[0]) - 33
            result.append(
                [*z, 2, 32 + i, first, 9, 2] if last else [*z, 13, first, 32 + i, 13, 9]
            )
        return result

    live = {
        k: score(-1 if k in ("ref", "only") else 1 if k == "h22" else 0)
        for k in p.MODES
    }
    for key, (start, _) in p.EDGES.items():
        for s in ("plus", "minus"):
            live[key + "." + s] = live[start]
    fixed = {k: score(-1) for k in r.data.ENDPOINTS}
    crossed = {}
    for edge, (start, _) in p.EDGES.items():
        crossed[edge] = {}
        for dest in r.data.targets(edge):
            # Synthetic response is entirely carried by V. Blocking 116 eliminates the effect.
            z = {code: live[dest if code[1] == "1" else start] for code in p.CUBE}
            for j in ("116", "129"):
                z[j + "before"] = live[start]
                z[j + "after"] = live[start if j == "116" else dest]
                z[j + "one"] = live[dest if j == "116" else start]
            crossed[edge][dest] = z
    positions = {"ref": [5, -5] * 32}
    precision = {}
    early = {}
    for k in p.FIRST[1:]:
        step = 1 if k == "h22" else 0.125
        positions[k] = [5 - 3 * step, -5 + step] * 32
        precision[k] = {
            key: [[v, v, 0, v * v] for v in vals * 32]
            for key, vals in (
                ("both", [3 * step, -step]),
                ("common", [step, step]),
                ("split", [2 * step, -2 * step]),
            )
        }
        early[k] = {
            kind: live["ref"] if kind != "common" else live[k] for kind in p.P_EDITS
        }
    return {
        "positions": positions,
        "precision": precision,
        "live": live,
        "fixed": fixed,
        "early": early,
        "crossed": crossed,
        "geometry": {
            k: np.tile(np.eye(3), (2, 2, 1, 1)).tolist() for k in r.data.GEOMETRY
        },
        "calls": [[1, 0]] * 64,
    }


def test_worker_reconstruction_has_known_competitor_effect_and_all_signs():
    rows = [synthetic(j) for j in range(3)]
    for j, row in enumerate(rows):
        first = np.array([ord(w[0]) - 33 for pair in p.pairs()[j:96:3] for w in pair])
        r.data.validate(row, first)
    items, summary = r.collect(rows, 1)
    t = r.old.test_effects(items, summary["gates"], np.ones((2, 96)))
    y, ok = direct([{"rows": [{}, x]} for x in rows], 1, summary)
    assert audit(y, ok, t) * 16 == 113280
    result = t["verdict"]
    assert (
        result["U0.total.A.gap"]
        == result["U1.value11.C.gap"]
        == result["U0.total.A.dominance"]
        == 1
    )
    assert result["U0.shared1.C.partner"] == -1
    assert result["U0.gate11.A.gap"] == result["U0.total.C.target"] == 0
    assert (
        result["U1.need116.A.gap"]
        == result["U1.only116.A.gap"]
        == result["U1.specific.A.gap"]
        == 1
    )
    assert result["h22_split.C.gap"] == result["near_givenCommon.C.gap"] == 1


def test_recipient_can_affect_the_effect_of_the_same_shared_value():
    z = {k: 0 for k in r.data.CROSSED}
    z.update({"111": 9, "100": 2, "110": 4, "101": 3, "011": 2, "010": 1, "001": 1})
    y = r.expert_scores(z, 4)
    assert y["shared0"] == 2 and y["shared1"] == 7 and y["native"] == 5
    assert y["value11"] == 6 and y["gate11"] == 5 and y["favor1"] == 1


def test_precision_gate_only_vetoes_dependent_contrasts():
    rows = [synthetic(j) for j in range(3)]
    z = rows[2]["precision"]["h22.plus"]["common"][3]
    z[1], z[2] = 0, z[0]
    _, row = r.collect(rows, 1)
    gates = row["gates"]
    assert not gates["h22_common"] and not gates["h22_interaction"]
    assert gates["h22_split"] and gates["h22_givenSplit"] and gates["near_common"]
    assert gates["h22_total"] and gates["R0"]


@pytest.mark.parametrize(
    "name", ["precision", "late", "calls", "geometry", "missed", "endpoint"]
)
def test_inconsistent_measurement_rejected(name):
    row = synthetic(0)
    if name == "precision":
        row["precision"]["h22"]["split"][0][0] = 0
    if name == "calls":
        row["calls"].pop()
    if name == "geometry":
        row["geometry"]["R0"][1][0][1][0] = 3
    if name == "late":
        row["crossed"]["R0"]["rest"].pop("129after")
    if name == "missed":
        row["early"]["h21"].pop("split")
    if name == "endpoint":
        row["crossed"]["U1"]["ref"]["111"] = row["live"]["rest"]
    with pytest.raises(ValueError):
        r.data.validate(row, np.zeros(64))
