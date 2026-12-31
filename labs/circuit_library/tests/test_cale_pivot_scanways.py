"""Check branch numbering, held-out lists and the causal lag convention."""

import json

import pytest

from experiments.cale import pivot_scanways as p


def test_shapes_and_paths():
    assert p.spec() == json.loads((p.ROOT / "pivot-scanways-inputs.json").read_bytes())
    assert len(p.stems()) == 192
    assert set(p.ROWS) == {
        (c, i) for c in range(2) for i in range(24) if i // 4 % 3 != 1
    }

    def used(mod):
        return {
            frozenset(w)
            for s in mod.stems()
            for i in (0, 2)
            for w in mod.diction.prev.variants(s)[i]
        }

    fresh = used(p)
    assert (
        len(fresh) == 384
        and fresh.isdisjoint(used(p.prev))
        and fresh.isdisjoint(used(p.prev.prev))
    )
    assert all(len(x) == 6 and x.isdisjoint("UCAD") for x in fresh)
    assert len(p.ARMS) == len(set(p.ARMS)) == 132
    assert [p.width(j) for j in range(34, 40)] == [4, 4, 16, 16, 64, 64]
    for j in range(34, 40):
        assert p.CALLS[j] == 32 * (6 + 2 * p.width(j))


def test_filter_splice_can_be_undone_without_changing_any_other_row():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_scanways_gpu as g

    a, b = torch.randn(2, 3, 48, 64)
    c = g.merge(a, b[:, :, -1])
    assert c[:, :, :63].equal(a[:, :, :63])
    assert c[:, :, -1].equal(b[:, :, -1])
    assert g.merge(c, a[:, :, -1]).equal(a)


def test_real_taps_have_negative_control_and_restore_after_failure():
    torch = pytest.importorskip("torch")
    from torch.nn.functional import conv1d

    from experiments.cale import pivot_scanways_gpu as g

    conv = torch.nn.Conv1d(8192, 8192, 4, groups=8192, bias=False)
    with torch.no_grad():
        torch.manual_seed(749)
        ref = conv.weight.detach().clone()
        x = torch.zeros(1, 8192, 64)
        y = x.clone()
        y[:, :, 61] = 1

        def evaluate(m, h, *args):
            return conv1d(h, m.weight, padding=3, groups=8192)[:, :, :64]

        expected = [evaluate(conv, h)[:, :, -1] for h in (x, y)]
        count = g.tap_audit(conv, evaluate, [x, y], 36, {}, ref, expected)
        assert count[0] == count[2] > 0 and count[1] == 0 and conv.weight.equal(ref)

        def fail(*args):
            raise RuntimeError("injected")

        with pytest.raises(RuntimeError, match="injected"):
            g.tap_audit(conv, fail, [x, y], 38, {}, ref, expected)
        assert conv.weight.equal(ref)
