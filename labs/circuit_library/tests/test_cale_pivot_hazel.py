"""Validate isolation of the new lists, parameters and replacement indices."""

import json

import pytest

from experiments.cale import pivot_hazel as p


def test_frozen_control_sets_and_disjoint_stems(tmp_path):
    assert p.spec() == json.loads((p.ROOT / "pivot-hazel-inputs.json").read_bytes())
    assert p.spec()["pairs"] != p.old.spec()["pairs"]
    weights, sets = p.selection()
    assert tuple(sets) == p.SETS
    assert set(sets["T32"]).isdisjoint(sets["M32"])
    assert len(weights) == 3
    for k in sets:
        assert len(sets[k]) == int(k[1:])
        assert sets[k] == sets[k[0] + "32"][: int(k[1:])]
    (tmp_path / "pivot-spruce.json").write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        p.selection(tmp_path)
    seen, full, middle = p.history()
    for pair in p.pairs():
        for w in pair:
            assert frozenset(w) not in full and frozenset(w[1:5]) not in middle
            assert all(frozenset(q) not in seen for q in (w[:-1], w[1:]))
    assert len({frozenset(pair[0][1:5]) for pair in p.pairs()}) == 96
    assert len({tuple(x) for x in p.pairs()}) == 288


def test_physical_write_is_local_and_recovers_even_on_error():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_hazel_gpu as w

    proj = torch.nn.Linear(8, 4, bias=False)
    source = proj.weight.detach().clone()
    x = torch.arange(16.0).reshape(2, 8)
    for code in (False, True):
        try:
            with w.ablate(proj, source, [3, 5]):
                assert proj(x).equal(
                    w.replace(x, torch.zeros_like(x), [3, 5]) @ source.T
                )
                if code:
                    raise LookupError
        except LookupError:
            assert code
        assert proj.weight.equal(source) and x[0, 3] == 3


def test_target_restoration_and_reverse_are_complementary():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_hazel_gpu as w

    x = torch.arange(64 * 512).reshape(64, 512)
    y = -x - 1
    for indices in p.selection()[1].values():
        a = w.replace(x, y, indices)
        b = w.replace(y, x, indices)
        assert torch.equal(a + b, x + y)
        assert torch.equal(a[:, indices], y[:, indices])
        assert ((a != x).sum(1) == len(indices)).all()
