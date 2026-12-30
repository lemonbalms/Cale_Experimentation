import pytest

from experiments.cale import pivot_quartet as p


def test_quartets_hold_every_other_character_fixed_and_have_no_overlap():
    assert (
        p.frozen()["plan"]
        == "ee1dfcd33d097470c90f26618ac52c3c5ab4211f1d544e13c1ccf1c8b9cc3f04"
    )
    old, seen = p.history()
    for panel in p.PLAN["panels"]:
        assert len(panel) == 96
        for i, words in enumerate(panel):
            assert len({w[:3] for w in words}) == 1 and len({w[-1] for w in words}) == 4
            assert sum(w[-1] in "WXYZ" for w in words) == (2, 3, 3, 4)[i // 24]
            prefix = frozenset(words[0][:3])
            assert prefix not in seen
            seen.add(prefix)
            for w in words:
                assert len(set(w)) == 4 and frozenset(w) not in old
                old.add(frozenset(w))
    for j in range(3):
        first, last = [p.Study(name).metadata(j) for name in ("first", "last")]
        assert first["cue"] != last["cue"] and first["pairs"] == last["pairs"]
        assert all(len(panel) == 32 for panel in first["pairs"])


def test_every_trial_averages_only_the_intended_sources():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_quartet_gpu as m

    t.manual_seed(346)
    x = t.randn(4, 2, 4096, dtype=t.bfloat16).repeat(16, 1, 1)
    row = {}
    y = m.change((x,), row)[0]
    assert x[:, :-1].equal(y[:, :-1])
    z = y.reshape(16, 4, 2, 32, 128)[:, :, -1]
    for i in range(4):
        for arm, name in enumerate(p.ARMS):
            ids = [28, 29] if name.startswith("ctrl") else [18, 19]
            if name in ("clean", "undo"):
                use = [i]
            elif name.endswith("center"):
                use = range(4)
            elif name.endswith("zero"):
                use = []
            elif name == "rivals":
                use = [k for k in range(4) if k != i]
            else:
                j = (i + int(name[-1])) % 4
                use = [
                    k for k in range(4) if (k in (i, j)) != name.startswith("without")
                ]
            expected = x[i, -1].reshape(32, 128).clone()
            expected[ids] = (
                x[list(use), -1].float().mean(0).reshape(32, 128)[ids].bfloat16()
                if use
                else 0
            )
            assert z[arm, i].equal(expected)
    assert m.trace(y, row).equal(y)
    assert row["endpoints"][0] == row["endpoints"][-1]
    with pytest.raises(ValueError):
        m.change((y,), {})
