"""Independent checks of the published prefix-level scores and answers."""

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.cale import pivot_rival_view as v

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "cale"


def test_template_and_all_prefix_rows_match_sources():
    page = (ROOT / "pivot-rival.html").read_text()
    assert page == v.build() and "<script src" not in page and "@@DATA@@" not in page
    rows = json.loads(page.split('type="application/json">')[1].split("</script>")[0])
    assert [len(d) for d in rows] == [192] * 3
    assert all(len(a) == n for x, n in zip(rows, (6, 6, 8), strict=True) for _, a in x)
    assert len({frozenset(words[0][:3]) for d in rows for words, _ in d}) == 576


def test_carry_sensitivity_to_paired_baseline_drift():
    """Exploratory check only. Never discard a drifted prefix to pass a test."""
    raw = [v.c.read(ROOT, name)[0] for name in ("target", "control")]
    scores = [np.array([row["scores"]["letters"][:4] for row in r]) for r in raw]
    leaders = [np.array([row["scores"]["top"][:4] for row in r]) for r in raw]
    assert np.count_nonzero(leaders[0] != leaders[1], axis=(0, 1)).tolist() == [0, 21]
    assert abs(scores[0] - scores[1]).max() == 1.125
    report = json.loads((ROOT / "pivot-carry.json").read_text())
    drift = np.isin(np.arange(192), report["mismatch"]["clean"])
    assert drift.sum() == 157 and not report["mismatch"]["natural"]
    rows = np.array([values for _, values in v.paths(ROOT)])
    diff = rows[:, :4] - rows[:, 4:]
    assert np.all(diff[:, :2] > 0)
    assert np.allclose(diff[~drift, :2].mean(0), [0.37686, 0.33177], atol=5e-6)
    assert np.allclose(diff[drift, :2].mean(0), [0.38726, 0.34146], atol=5e-6)


@pytest.mark.parametrize("trial", ["midpoint", "quartet", "carry"])
def test_recount_answers_against_raw_top_two_and_audit_reversals(trial):
    report = json.loads((ROOT / f"pivot-{trial}.json").read_text())
    carry = trial == "carry"
    mid = trial == "midpoint"
    keys = ["midpoint"] if mid else list(report["hashes"])
    count = 0
    for layout in keys:
        hashes = report["hashes"] if mid else report["hashes"][layout]
        for filename in hashes:
            obj = json.loads((ROOT / filename).read_text())
            for n, row in enumerate(obj["scores"]):
                words = obj["pairs"][n // 32][n % 32]
                correct = (
                    [c for w in words for c in (w[0], w[-1])]
                    if mid
                    else [w[0 if layout == "first" else -1] for w in words]
                )
                batch = obj["natural"][4 + n // 16]
                idx = 4 * (n % 16)
                for k, record in row["scores"].items():
                    assert record[:4] == record[-4:]
                    if carry:
                        assert (
                            record[4:8] == record[52:56] and record[:4] == record[56:60]
                        )
                for k in ("top", "values"):
                    assert len(batch[k]) == 64
                scores = {
                    k: row["scores"][k] + batch[k][idx : idx + 4]
                    for k in ("top", "values", "letters")
                }
                for i, (top, vals, letters) in enumerate(
                    zip(scores["top"], scores["values"], scores["letters"], strict=True)
                ):
                    assert top[0] == ord(correct[i % 4]) - 33 and vals[0] > vals[1]
                    assert letters[top[0] - 32] == vals[0]
                    count += 1
    assert count == len(keys) * 192 * 17 * 4


def test_stored_summary_uses_exact_scores_and_frozen_thresholds():
    for experiment, number in [("midpoint", 204), ("quartet", 84), ("carry", 68)]:
        obj = json.loads((ROOT / f"pivot-{experiment}.json").read_text())
        assert obj["family"] == 512
        cohorts = list(obj["cohorts"].values())
        for c in cohorts:
            assert len(c["tests"]) == number
            for key, row in c["tests"].items():
                assert len(row["lower"]) == (2 if key.endswith(".margin") else 1)
                assert np.isclose(np.mean(row["panels"]), row["mean"], atol=1e-9)
                assert row["pass"] == (min(row["lower"] + row["panels"]) > 0)
        assert obj["repeated"] == {
            k: all(c["verdict"][k] for c in cohorts) for k in cohorts[0]["verdict"]
        }
