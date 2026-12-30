"""Exact synthetic oracle and independent recount of all recipient-specific outcomes."""

import json
from collections import Counter
from copy import deepcopy

import numpy as np
import pytest

from experiments.cale import pivot_plane_report as r


def test_scores_distinguish_true_erase_from_competing_transfer():
    words = r.p.panels()[1][:96]
    rows = []
    for q in words:
        ends = [ord(w[-1]) - 65 for w in q]
        row = {}
        for key, n in (("scores", 16), ("full", 5)):
            scores = {"letters": [], "values": [], "top": []}
            for arm in range(n):
                step = arm % 4
                for j, i in enumerate(ends):
                    v = [0] * 26
                    v[i] = 10
                    d = ends[(j + (step or 1)) % 4]
                    if key == "full" or arm // 4 in (0, 2):
                        if step:
                            v[d] += 3
                        elif key != "full":
                            v[i] -= 2
                    scores["letters"].append(v)
                    scores["top"].append([i + 32, d + 32])
                    scores["values"].append([v[i], v[d]])
            row[key] = scores
        row["decoder"] = [np.eye(4)[ends].tolist(), np.zeros((4, 4)).tolist()] * 2
        row["dose"] = np.ones((2, 4, 4, 2)).tolist()
        rows.append(row)
    summary = r.by_group(words, "ABCD", rows)
    assert all(summary["verdict"].values())
    assert summary["erase"] == {
        "natural": 2,
        "unrelated": 0,
        "induced": 2,
        "control": 0,
    }
    assert summary["swap"] == {
        "natural": 3,
        "unrelated": 0,
        "induced": 3,
        "control": 0,
        "full": 3,
    }
    assert summary["decoded"] == {
        "natural": 384,
        "unrelated": 0,
        "induced": 384,
        "control": 0,
    }
    rows[2]["dose"][0][2][1][1] = 1.031
    failed = r.by_group(words, "ABCD", rows)
    assert not failed["verdict"]["natural.swap"]
    assert failed["verdict"]["natural.erase"] and failed["verdict"]["induced.swap"]


def test_projection_audit_rejects_invalid_data():
    row = json.loads((r.p.ROOT / "pivot-378/plane-0.json").read_text())["records"][0]
    original = {k: v[:4] for k, v in row["full"].items()}
    r.validate(row, original)
    bad = deepcopy(row)
    bad["full"]["letters"][16][0] += 1
    with pytest.raises(ValueError, match="native readout"):
        r.validate(bad, original)
    bad = deepcopy(row)
    bad["dose"][1][3][0][1] = -1
    with pytest.raises(ValueError, match="displacement"):
        r.validate(bad, original)


def test_rebuild_all_score_shifts_and_active_winners_from_individual_rows():
    saved = json.loads((r.p.ROOT / "pivot-plane.json").read_text())
    assert r.main() == saved
    seen = set()
    counts = Counter()
    donor_wins = Counter()
    decoded = Counter()
    totals = Counter()
    for job in range(3):
        raw = json.loads((r.p.ROOT / f"pivot-378/plane-{job}.json").read_text())
        for row in raw["records"]:
            i = row["item"]
            assert i not in seen
            seen.add(i)
            cohort, qid = divmod(i - 96, 192)
            family, stem = divmod(qid, 96)
            group = saved["cohorts"]["AB"[cohort]][r.p.FAMILIES[family]]
            z = group["stems"][stem]
            answers = [ord(c) - 65 for c in z["order"]]
            for bank, matrix in zip(r.BANKS, row["decoder"], strict=True):
                for idx, values in zip(answers, matrix, strict=True):
                    expected = idx - min(answers)
                    decoded[cohort, family, bank] += int(
                        values[expected] == max(values)
                        and values.count(max(values)) == 1
                    )
            for a, arm in enumerate(r.ARMS):
                raw = row["full"] if a >= 16 else row["scores"]
                k = (a - 16 if a >= 16 else a) * 4
                for j, idx in enumerate(answers):
                    winner = raw["top"][k + j][0]
                    vals = raw["values"][k + j]
                    counts[cohort, family, arm] += int(
                        winner == 32 + idx and vals[0] > vals[1]
                    )
                    baseline = row["full"]["letters"][j]
                    current = raw["letters"][k + j]

                    def margin(v, letter, answers=answers, idx=idx):
                        rivals = [x for x in answers if x not in (letter, idx)]
                        return v[letter] - sum(v[x] for x in rivals) / len(rivals)

                    if a % 4:
                        letter = answers[(j + a) % 4]
                        donor_wins[cohort, family, arm] += int(
                            winner == 32 + letter and vals[0] > vals[1]
                        )
                        totals[i, "swap", a // 4] += (
                            margin(current, letter) - margin(baseline, letter)
                        ) / 12
                    elif a < 16:
                        totals[i, "erase", a // 4] += (
                            margin(baseline, idx) - margin(current, idx)
                        ) / 4
            for key in ("erase", "swap"):
                for bank, measured in enumerate(z[key]):
                    assert totals[i, key, bank] == pytest.approx(measured, abs=1e-10)
    assert len(seen) == 384
    for c, label in enumerate("AB"):
        for j, f in enumerate(r.p.FAMILIES):
            outcomes = saved["cohorts"][label][f]["outcomes"]
            for bank in r.BANKS:
                assert (
                    decoded[c, j, bank] == saved["cohorts"][label][f]["decoded"][bank]
                )
            for a in r.ARMS:
                assert counts[c, j, a] == outcomes[a]["correct"]
                if "donor" in outcomes[a]:
                    assert donor_wins[c, j, a] == outcomes[a]["donor"]
