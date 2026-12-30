from types import SimpleNamespace

import pytest

from experiments.cale import pivot_dispatch as p


def test_five_letter_split_and_frozen_positions():
    assert (
        p.frozen()["plan"]
        == "2cf4b3a3a2f1d5d31fe440cec3023203faabd5db3f248d3c7eadd84843316446"
    )
    assert (p.frozen()["meta"]["trial_length"], p.frozen()["meta"]["last_letter"]) == (
        64,
        55,
    )
    panels = p.groups()
    assert [len(a) for a in panels] == [32, 96, 96]
    words = [w for panel in panels for four in panel for w in four]
    assert len(set(map(frozenset, words))) == 896
    stems = {frozenset(w[:4]) for w in words}
    used, _ = p.old.history()
    for panel in p.old.PLAN["panels"]:
        for four in panel:
            used.update(map(frozenset, four))
    assert stems.isdisjoint(used) and len(stems) == 224
    for panel in panels:
        for n, four in enumerate(panel):
            assert len({w[:4] for w in four}) == 1
            assert {w[-1] for w in four} == set(p.ENDS[4 * n // len(panel)])
    for i in (1, 2, 3):
        s = p.Study(i)
        assert s.samples()[1:] == panels[1:]
        assert [s.metadata(j)["pairs"][1] for j in range(3)] == [
            panels[-1][j::3] for j in range(3)
        ]


def test_expert_input_indices_weights_can_move_independently_without_aliasing():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_dispatch_gpu as g

    x = t.arange(64 * 3 * 2).view(-1, 2).float()
    ids = t.arange(64 * 3 * 8).view(-1, 8) % 251
    w = ids.float() * 0.001
    args = (x, ids, w)
    original = [a.clone() for a in args]
    for i, modified in enumerate(g.dispatch(args)):
        src = args[i].view(16, 4, 3, -1)
        result = modified.view_as(src)
        assert src[:, :, :-1].equal(result[:, :, :-1])
        assert args[i].equal(original[i])
        for slot in range(16):
            fixed = {1, 2, 5, 6} if i == 0 else {1, 3, 5, 7}
            assert result[slot, :, -1].equal(src[0 if slot in fixed else slot, :, -1])
    with pytest.raises(ValueError, match="eight routes"):
        g.dispatch((x, ids[:, :7], w[:, :7]))


def test_all_three_donors_restore_clean_and_repaired_projections():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_dispatch_gpu as g

    t.manual_seed(354)
    x = t.randn(4, 2, 4096, dtype=t.bfloat16).repeat(16, 1, 1)
    w = t.randn(2048, 4096, dtype=x.dtype)
    rec = SimpleNamespace(weights=g.carry.prior.variants(w, w.clone()))
    for shift in range(1, 4):
        args = g.project((x,), shift)
        row = {}
        z = g.pack(g.restore(args, g.g.linear(args[0], w), rec, row))
        assert z[0].equal(z[13]) and z[9].equal(z[14]) and z[0].equal(z[15])
        h = g.g.heads(g.pack(args[0])[:, :, -1])
        for slot, ids in ((1, [18, 19]), (5, [28, 29])):
            a = h[0, :, ids, :].float()
            assert h[slot, :, ids, :].equal(((a + a.roll(-shift, 0)) / 2).bfloat16())
