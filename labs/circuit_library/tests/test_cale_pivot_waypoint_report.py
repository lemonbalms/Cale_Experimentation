"""Audit the signs, controls, direct decisions and stem grouping independently."""

import numpy as np
import pytest

from experiments.cale import pivot_waypoint as p
from experiments.cale import pivot_waypoint_data as data
from experiments.cale import pivot_waypoint_report as r


def generated():
    f = np.zeros((len(p.ARMS), 96, 2))
    f[0] = 3
    f[1] = -3
    for arm, i in r.INDEX.items():
        if i < 2:
            continue
        layer, site, side, route = arm.split(".")
        hit = site == "late" and (int(layer) >= 24) and route != "closed"
        f[i] = 3 if (side == "put") != hit else -3
    return np.stack([f / 2, -f / 2])


def test_threshold_and_complement_are_separate_decisions():
    y = generated()
    results, x = r.analyze(y, True)
    assert list(x.shape) == [len(p.KEYS), 96]
    for rec in results:
        assert "24.late.mediated" in rec["gates"]
        assert "35.late.mediated" in rec["gates"]
        assert "16.late.open" not in rec["gates"]
        assert "35.word.mediated" not in rec["gates"]
    y[:, r.INDEX["24.late.back.closed"]] = y[:, 1] * -1
    gates = r.analyze(y, True)[0][0]["gates"]
    assert "24.late.mediated" not in gates and "24.late.controls" in gates
    y[:, r.INDEX["24.markers.put.open"]] = y[:, 1]
    gates = r.analyze(y, True)[0][0]["gates"]
    assert "24.late.open" in gates and "24.late.controls" not in gates
    assert not r.analyze(generated(), False)[0][0]["gates"]


def test_tail_matches_prior_exact_sign_calculation():
    rng = np.random.default_rng(394)
    values = rng.integers(-1, 5, size=(len(p.KEYS), 96))
    values[0] = 0
    values[1] = -1
    values[2, :24] = -1
    actual = r.signed(values, True)
    expected = r.core.signed_tests(
        dict(zip(p.KEYS, values, strict=True)), True, p.KEYS, p.FAMILY
    )
    for d in ("positive", "negative"):
        assert actual[d] == [key for key, s in expected.items() if s[d]["passed"]]
    assert actual["counts"][0] == [0, 0, 0, 0, 0, 0]


def test_aligned_scores_keep_the_two_runner_identities_separate():
    y = np.zeros((2, len(p.ARMS), 9, 96, 2, 8), dtype=np.float32)
    y[..., 0] = 4
    y[..., 1] = 9
    y[..., 6] = 3
    y[..., 7] = 3
    for j, (q, k, site) in enumerate(p.prev.TERMS, 1):
        if q == k == 1 and site == 58:
            y[:, :, j, ..., 1] += 2
            y[:, :, j, ..., 6] += 5
            y[:, :, j, ..., 7] -= 6
    for col, expected in [(1, 2), (6, 5), (7, -6)]:
        assert (r.lead(y, col) == expected).all()


def test_interleaving_reassembles_cohorts_not_sequential_job_blocks():
    all_rows = np.arange(7 * 96 * 2 * 8).reshape(7, 96, 2, 8)
    jobs = [all_rows[:, j::3].reshape(7, 64, 8) for j in range(3)]
    assert np.array_equal(data.join(jobs), all_rows)


def test_tie_is_a_loss_and_not_a_competitor_victory():
    y = np.tile([5, 1, 32, 40, 5, 3, 3, 2], (3, 96, 2, 1)).astype(float)
    y[1, 5, 0] = [5, 1, 32, 40, 5, 5, 5, 2]
    y[1, 7, 1] = [3, 1, 40, 32, 4, 3, 4, 2]
    y[2, 7, 1] = [3, 5, 33, 32, 5, 3, 1, 2]
    out = data.events([data.transition(y)], ["base", "swap", "restore"])
    assert out["swap"]["lost"] == 2 and out["swap"]["stillAboveOtherEnd"] == 2
    assert out["swap"]["tiedLoss"] == out["swap"]["runnerLoss"] == 1
    assert out["restore"]["endLoss"] == 1 and out["restore"]["lost"] == 1


def test_disallow_repeated_arm_names():
    with pytest.raises(ValueError):
        data.events([{}], ["native", "native"])


def test_all_placements_and_question_pairs_are_aggregated():
    native = np.tile([5, 1, 32, 40, 5, 3, 3, 3], (64, 1)).astype("float32")
    jobs = [
        [
            {"scores": np.tile(native, (len(data.LABELS), 1, 1)), "tied": [False] * 64}
            for i in range(24)
        ]
        for j in range(3)
    ]
    values = generated()
    live = []
    corner = p.CUES.index((0, 0, 58))
    for j in range(3):
        variants = []
        for w in (0, 1):
            y = np.tile(native, (len(p.ARMS), 9, 1, 1))
            y[:, corner, :, 1] += values[w, :, j::3, :].reshape(len(p.ARMS), 64)
            variants.append(y)
        live.append([variants[(k // 2) % 2] for k in range(24)])
    items = [r.row(live, jobs, p.Shard(0), b * 12, q) for b in (0, 1) for q in (0, 1)]
    summary = r.summary(items, r.core.draws(p)[:250])
    assert summary["common"] == 4 * 192 and summary["valid"] == 4
    assert summary["end"]["passed"]["30.late.mediated"] == 4
    assert summary["end"]["split"]["30.late.mediated"] == 8
    assert summary["end"]["ci"]["total"] == [6.0, 6.0, 6.0]
    assert not summary["listSecond"]["passed"]
    assert summary["direct"]["native"]["won"] == 4 * 384


def test_full_direct_measurements_when_available():
    if not (p.ROOT / "pivot-702/prefix-0.json").exists():
        pytest.skip("unrestricted captures not included")
    for j in range(2):
        if (p.ROOT / f"pivot-{702 + j}/prefix-2.json").exists():
            doc = data.unrestricted(p.ROOT, p.Shard(j))
            assert len(doc["rows"]) == 24 and doc["unequal"]["native"]["n"] == 3072
            assert doc["equal"]["native"]["n"] == 1536
