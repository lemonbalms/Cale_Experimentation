import numpy as np
import pytest

from experiments.cale import pivot_spine_report as r


def test_allocates_interactions_after_subtracting_closed_effect():
    assert r.contributions(
        [2 + int(i & 1) + 6 * (i == 7) for i in range(8)]
    ) == pytest.approx([3, 2, 2])


def test_opening_a_path_is_distinct_from_bypass_and_requires_the_source():
    p = r.p
    first, last = {}, {}

    def frame(on):
        return {
            "diff": np.full((96, 2), -1 if on else 1),
            "T": np.full((96, 2), on),
            "C": np.full((96, 2), not on),
        }

    active = [p.arm(p.FULL, i) for i in (2, 3, 6, 7)]
    for k in p.ARMS:
        first[k] = frame(False)
        last[k] = frame(k in active or k.startswith("axis"))
    prior = {"verdict": {k: {"forward": k == p.FULL} for k in p.SOURCES}}
    cell = r.evaluate((first, last), 0, prior)
    a = cell["verdict"][p.FULL]
    assert a["drop2"] and a["only2"] and not a["closed"] and not a["drop4"]
    assert not cell["verdict"]["axis"]["closed"]
    prior["verdict"]["axis"]["forward"] = True
    assert r.evaluate((first, last), 0, prior)["verdict"]["axis"]["closed"]
    assert sum(map(len, cell["tests"].values())) == 74
