"""Exercise every value destination in the packed paired schedule."""

import pytest

from experiments.cale import pivot_value as p


def test_panel_freeze_and_repair_endpoints():
    study = p.Study()
    prior = {frozenset(w) for panel in p.PAST for w in panel}
    samples = {frozenset(w) for panel in study.panels() for w in panel}
    assert len(samples) == 192 and samples.isdisjoint(prior)
    assert study.GROUPS == ("300", "301")
    assert [study.I[k] for k in p.REPAIRS] == list(range(28, 32))
    assert [study.I[k] for k in p.REPAIRS.values()] == [study.I["0111"]] * 2 + [9] * 2
    assert len(study.metadata(2)["words"]) == 128


def test_history_and_current_value_are_independent_for_each_background():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_value_gpu as g

    native = torch.zeros(32, 2, 5, 7)
    opposite = native.clone()
    for i, e in g.CLOSED.items():
        native[i, :, 2:, -3:] = int(e == g.c.FIRST)
        opposite[i, :, 2:, -3:] = int(e == g.c.PAIR)
    x, y = native.flatten(0, 1), opposite.flatten(0, 1)
    for repair in (False, True):
        out = g.pack(g.assemble(x, y, 2, repair))
        (indexed,) = g.flips(False, repair)
        for tag in p.p.CELLS:
            j = g.r.I[tag]
            e, i, h, f = map(int, tag)
            assert (j in indexed) == (i != e)
            assert (out[j, :, 2:, -3:-1] == h).all() and (out[j, :, 2:, -1] == f).all()
        for j in range(28, 32):
            assert (j in indexed) == (int(repair) != int(j >= 30))
            assert (out[j, :, 2:, -3:-1] == int(repair or j % 2 == 1)).all()
            assert (out[j, :, 2:, -1] == int(repair or j % 2 == 0)).all()
        assert not out[:, :, :2].any() and not out[:, :, :, :-3].any()
    y[-1, 0, -2] = 9
    with pytest.raises(ValueError, match="non-value"):
        g.assemble(x, y, 2, True)


def test_same_layer_repair_is_checked_before_continuing():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_value_gpu as g

    h = torch.zeros(64, 5, 4)
    damaged = h.clone()
    damaged[56:, -1] = 2
    audit = {"reads": []}
    assert g.merge(h, h, damaged, h, 32, audit).equal(h)
    assert audit["reads"] == [[32, *[[4.0, 4.0]] * 4]]
    drift = h.clone()
    drift[56, -1] = 2
    with pytest.raises(ValueError, match="reassembly"):
        g.merge(h, h, damaged, drift, 32, audit)
