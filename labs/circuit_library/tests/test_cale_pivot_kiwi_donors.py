"""A donor in a pass cannot also be a recipient in that pass."""

import numpy as np

from experiments.cale import pivot_kiwi_donors as d


def test_same_worker_and_no_stem_reused_per_pass():
    first, second = d.split()
    for a, b in ((first, second), (second, first)):
        donors = (a + 3) % 96
        assert np.all(a % 3 == donors % 3)
        assert not set(a) & set(donors)
        assert set(b) == set(donors)
        assert len(a) == len(b) == 48


def test_one_parity_or_one_control_breaks_reproduction():
    ids, _ = d.split()
    a = np.ones(96)
    z = 0 * a
    assert d.assess(a, z, z, True)["pos"]["pass"]
    assert d.assess(-a, z, z, True)["neg"]["pass"]
    assert not d.assess(a, z, z, False)["pos"]["pass"]
    b = z.copy()
    b[ids] = 2
    assert not d.assess(a, z, b, True)["pos"]["pass"]
    assert not d.assess(a - b, z, z, True)["pos"]["pass"]
