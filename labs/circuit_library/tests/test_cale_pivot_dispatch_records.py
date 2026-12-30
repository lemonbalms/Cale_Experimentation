"""Recount the published five-letter contrasts directly from the raw token records."""

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.cale import pivot_dispatch, pivot_injection
from experiments.cale import pivot_dispatch_report as r

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "cale"


@pytest.mark.parametrize(
    ("p", "key"), [(pivot_dispatch, "dispatch"), (pivot_injection, "injection")]
)
def test_raw_unique_answers_and_all_counterbalanced_contrasts(p, key):
    out = json.loads((ROOT / f"pivot-{key}.json").read_text())
    count = 0
    for ci, cohort in enumerate(("A", "B")):
        c = out["cohorts"][cohort]
        words = p.PLAN["panels"][ci + 1]
        totals = np.zeros((96, 16))
        wins = np.zeros_like(totals)
        for shift in (1, 2, 3):
            errors = {}
            labels = (*p.ARMS, "natural")
            for j in range(3):
                obj = json.loads(
                    (ROOT / f"pivot-{p.GROUPS[shift][0]}/{key}-{j}.json").read_text()
                )
                assert obj["shift"] == shift and obj["pairs"][ci] == words[j::3]
                for t in range(32):
                    stem = 3 * t + j
                    letters = [ord(w[-1]) - 65 for w in words[stem]]
                    pos = t + 32 * ci
                    native = obj["natural"][4 + pos // 16]
                    z = obj["scores"][pos]["scores"]
                    for u in range(4):
                        idx = u + (pos % 16) * 4
                        word = words[stem][u]
                        original = native["top"][idx][0]
                        if original != letters[u] + 32:
                            errors.setdefault("natural", []).append((word, original))
                        assert native["values"][idx][0] > native["values"][idx][1]
                        assert (
                            native["letters"][idx][original - 32]
                            == native["values"][idx][0]
                        )
                        count += 1
                        donor = letters[(u + shift) % 4]
                        others = set(letters) - {donor, letters[u]}
                        for slot in range(16):
                            index = 4 * slot + u
                            winner = z["top"][index][0]
                            vals = z["values"][index]
                            if winner != letters[u] + 32:
                                errors.setdefault(labels[slot], []).append(
                                    (word, winner)
                                )
                            assert vals[0] > vals[1]
                            assert z["letters"][index][winner - 32] == vals[0]
                            count += 1
                            for table, vec in (
                                (totals, z["letters"][index]),
                                (wins, [int(winner == k + 32) for k in range(26)]),
                            ):
                                table[stem, slot] += vec[donor] - 0.5 * sum(
                                    vec[k] for k in others
                                )
            # One natural error is real, including under both reverse controls.
            expected = {}
            if key == "injection" and cohort == "B":
                expected = {
                    labels[j]: [("IZVQA", 36)]
                    for j in (0, 1, 5, 6, 7, 8, 10, 12, 13, 15, 16)
                }
            assert errors == expected
            for label in labels:
                audit = c["audit"][str(shift)]["scores"][label]
                assert audit["correct"] == 384 - len(errors.get(label, []))
                assert audit["ties"] == 0
        for metric, table in (("margin", totals), ("wins", wins)):
            for name in r.TYPES:
                for arm in p.PATHS:
                    slot = p.I[name + "." + arm]
                    scores = (table[:, slot] - table[:, 0]) / 12
                    assert np.allclose(
                        scores, c["prefixes"][metric][name][arm], atol=1e-12, rtol=0
                    )
        for name, t in c["tests"].items():
            assert t["pass"] == (min(t["lower"] + t["panels"]) > 0)
            assert abs(sum(t["panels"]) / 4 - t["mean"]) < 2e-9
            assert len(t["lower"]) == (2 if name.endswith(".margin") else 1)
    assert count == 192 * 4 * 17 * 3
    assert out["repeated"] == {
        k: all(c["verdict"][k] for c in out["cohorts"].values())
        for k in out["repeated"]
    }
