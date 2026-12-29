"""All four logits and both undo controls must survive conditional edits."""

import pytest

from experiments.cale import keypath_data as m


def test_exact_replay_and_twelve_prior_shards():
    assert m.validated(m.p.ROOT)["scores"] == 59904
    for seed in m.p.SEEDS:
        x = m.inputs()[str(seed)]
        assert x["input"]["lengths"] == [94]
        assert x == m.p.contract(seed, m.p.generate(seed), x["input"])


@pytest.mark.parametrize(
    "key",
    [
        "0",
        "pass.read.00b",
        "cut.read.bbb",
        "undo.u1",
        "cut.read.undo",
        "second.pass.triple",
    ],
)
def test_different_raw_scores_fail_replay(key):
    z = {k: [0.0, 1, 0, 0] for k in m.p.ARMS}
    r = {"scores": z, "prefix": [0] * 4}
    m.replay(r, r)
    changed = r | {"scores": z | {key: [0.0, 1.125, 0, 0]}}
    with pytest.raises(ValueError):
        m.replay(changed, r)
