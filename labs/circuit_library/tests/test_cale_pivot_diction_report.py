"""Synthetic controls for the lexical mediation contrasts and decision audit."""

from itertools import permutations

import numpy as np
import pytest

from experiments.cale import pivot_diction as p
from experiments.cale import pivot_diction_report as r
from experiments.cale import pivot_diction_verify as verify


def test_factor_shares_agree_with_every_order_and_partition_shift():
    f = np.random.default_rng(698).normal(size=(r.M, 96))
    expected = {k: np.zeros(96) for k in p.FACTORS}
    for order in permutations(range(4)):
        ix = 0
        for j in order:
            expected[p.FACTORS[j]] += (f[ix] - f[ix | 1 << j]) / 24
            ix |= 1 << j
    got = r.contrasts([f / 2, -f / 2])
    for name, x in expected.items():
        np.testing.assert_allclose(got["phi." + name], x, atol=1e-12)
    for m in p.MASKS[1:]:
        if m != p.FULL:
            np.testing.assert_allclose(
                got[m + ".put"] + got[p.complement(m) + ".back"],
                got["shift"],
                atol=1e-12,
            )


def test_only_the_inserted_mediator_and_its_controlled_patch_pass():
    y = np.zeros((r.N, 96))
    for m in p.MASKS:
        value = (
            -3
            if m in ("late", "valueLate")
            or ("V" in m and m in p.CUBE)
            or (
                m.startswith("except.") and m not in ("except.late", "except.valueLate")
            )
            else 3
        )
        y[r.INDEX[p.arm(m, (0, 1, 58))]] = value
    fields = r.expand(y)
    assert (fields["damage"] == 0).all()
    contrasts = r.contrasts([fields["lead"], -fields["lead"]])
    flags = r.assess(contrasts, True)["gates"]
    assert (
        flags["original"]
        and flags["full"]
        and flags["V"]
        and not flags["Q"]
        and not flags["K"]
    )
    assert (
        flags["late.specific"] and flags["valueLate.specific"] and not flags["keyLate"]
    )
    assert not any(r.assess(contrasts, False)["gates"].values())


def test_same_arm_can_save_a_margin_without_returning_the_answer():
    y = np.tile([3, 2, 32, 33, 3, 2, 0, 0], (r.N, 96, 1)).astype(float)
    runners = np.full((r.N, 96), 2.0)
    y[r.SWAP, :3] = [1, 2, 33, 34, 2, 1, 0, 0]
    y[r.BACK["late"], :2] = [3, 2, 35, 32, 4, 3, 0, 0]
    y[r.BACK["late"], 3] = [2, 2, 32, 33, 2, 2, 0, 0]
    obs = r.events(y, runners, np.zeros(96, bool))
    assert obs["lost"] == obs["runnerWins"] == 3
    assert obs["late.runnerBack"] == 3 and obs["late.runnerOnly"] == 2
    assert obs["late.won"] == obs["late.new"] == 1
    assert obs["common"] == 1 and obs["only61"] == 2
    ids = np.tile([[32], [33]], (1, 96))
    verify.runner(y, runners, ids)
    runners[r.SWAP, 0] = 3
    with pytest.raises(ValueError, match="fixed ID"):
        verify.runner(y, runners, ids)


def test_only_jointly_correct_rows_enter_both_runner_tests():
    words = []
    for n in (0, 1):
        good = np.ones(96, bool)
        good[n] = False
        x = {s: {k: np.ones((r.M, 96)) for k in p.EFFECTS} for s in p.STAGES}
        words.append((x, good))
    values, total = r.combine(words)
    assert total == 94
    for (s, _), a in values.items():
        assert a.shape == (2, r.M, 96)
        assert not (a[:, :, 2:] != 1).any()
        assert (a[:, :, :2] == int(not s.startswith("runner"))).all()


def test_probe_rejects_change_before_the_source_or_inconsistent_counts():
    x = np.zeros((432, 2, 2, 12))
    x[:, :, :, 1] = 32
    assert verify.check_probe(x).shape == (36, 12, 2, 2, 12)
    x[99, 0, :, 0] = 1
    with pytest.raises(ValueError, match="mutation"):
        verify.check_probe(x)
    x[99, 0, 0, 0] = 0
    with pytest.raises(ValueError, match="distance"):
        verify.check_probe(x)


def test_reassembly_keeps_order_and_scope_of_all_three_workers():
    a = np.arange(r.N * 192).reshape(r.N, 96, 2)
    jobs = [[a[:, k::3].reshape(r.N, 64)] for k in range(3)]
    for z in (0, 1):
        assert np.array_equal(r.join(jobs, 0, z, lambda t: t), a[:, :, z])
