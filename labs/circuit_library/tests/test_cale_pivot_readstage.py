import json

import pytest

from experiments.cale import pivot_readstage as p


def test_roles_across_new_cohorts():
    assert p.spec() == json.loads((p.ROOT / "pivot-readstage-inputs.json").read_bytes())
    assert (
        len(set(json.loads((p.ROOT / "pivot-readstage-tokens.json").read_bytes()))) == 3
    )
    fresh = {frozenset(q) for s in p.stems() for q in p.panels(s)}
    assert len(fresh) == 3840 and fresh.isdisjoint(p.used()[2])
    assert p.N == 43 and len(p.stems()) == 768
    for j in range(3):
        assert p.words(j, 0) == p.prior.words(0, 0)
        for i in range(4):
            for n in (1, 4, 7):
                assert (
                    p.words(j, n + i * 9) == p.stems()[192 * i + j : 192 * (i + 1) : 3]
                )


def test_rules_are_predictive_and_do_not_contain_joint_target():
    assert p.CALLS[38:] == (43 * 39, 43 * 46)
    assert len(p.ARMS) == len(set(p.ARMS)) == 53
    for terms in p.RULES.values():
        assert "15" not in terms and sum(terms.values()) == 1
    for rule, degree in (("single", 1), ("second", 2), ("third", 3)):
        for mask in range(16):
            if mask.bit_count() <= degree:
                assert (
                    sum(w for k, w in p.RULES[rule].items() if (int(k) & mask) == mask)
                    == 1
                )


def test_reinserted_states_and_strict_subset_rules():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_readstage_gpu as gpu

    gen = t.Generator().manual_seed(817)
    a, b = t.randn(2, 64, 32, 128, generator=gen, dtype=t.bfloat16)
    m = t.randn(32, 128, generator=gen)
    v, geo = gpu.vectors(a, b, m)
    assert v["1"].equal(a) and v["15"].equal(b) and geo.shape == (64, 5)
    assert v["undo"].equal(a) and not v["8"][:, 2:4].any()
    assert v["7"][:, 2:4].equal(b[:, 2:4]) and v["7"][:, :2].equal(a[:, :2])
    assert v["3"].equal(gpu.old.update(a, m[2:4]))
    assert v["13"].equal(gpu.old.update(b, -m[2:4]))
    proper = {k: z for k, z in v.items() if k != "15"}
    for rule in ("heads", "pair"):
        assert gpu.predict(proper, rule).equal(b)
    x = t.randn(4096, 8, generator=gen)
    y = t.randn(64, 8, generator=gen)
    patched = gpu.patch(x, y)
    assert gpu.tip(patched).equal(y)
    assert patched.reshape(64, 64, 8)[:, :63].equal(x.reshape(64, 64, 8)[:, :63])
    assert not x.equal(patched)
