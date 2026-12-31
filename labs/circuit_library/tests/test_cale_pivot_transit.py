"""Study design, matched banks and two-cut state check."""

import json

import pytest

from experiments.cale import pivot_transit as p


def test_no_overlap_or_posthoc_selection():
    def groups(seq):
        return {
            frozenset(w)
            for s in seq
            for row in p.prev.prev.prev.prev.variants(s)
            for w in row
        }

    assert len(groups(p.stems())) == 768
    assert groups(p.stems()).isdisjoint(groups(p.prev.stems() + p.prev.prev.stems()))
    assert p.spec() == json.loads((p.ROOT / "pivot-transit-inputs.json").read_bytes())
    assert p.CELLS == 32 and len(set(p.ARMS)) == 31
    for i, (j, n) in enumerate(p.ROWS):
        assert p.ROWS[i ^ 2] == (j, n ^ 2) and p.ROWS[i ^ 1] == (j, n ^ 1)
        assert p.Panel(j).words(n) == p.Panel(j).words(n ^ 2)
        assert p.Panel(j).indices(n)[1] != 1


def test_only_prefinal_changes_pass_the_first_cut():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_transit_gpu as g

    torch.set_num_threads(1)
    a = torch.zeros(2, 64, 4096)
    b = a.clone()
    b[:, 58:] = 1
    for name in p.BANKS:
        layer = g.bank_source(name, {"heads": a}, {"heads": b})
        y = g.bridge.replace(a, layer["heads"], p.BANKS[name])
        desired = torch.zeros_like(a)
        if name == "early0":
            desired[:, 58:63, :2048] = 1
        if name == "early1":
            desired[:, 58:63, 2048:] = 1
        if name == "final0":
            desired[:, 63, :2048] = 1
        if name == "all0":
            desired[:, 58:, :2048] = 1
        assert torch.equal(y, desired)
    b[:, 57] = 1
    with pytest.raises(ValueError, match="upstream"):
        g.bank_source("early1", {"heads": a}, {"heads": b})


def test_final_state_can_be_sent_and_reset_separately():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_transit_gpu as g

    a = torch.arange(3 * 64 * 9).view(3, 64, 9)
    b = -a
    u, v = g.split(a, b)
    assert torch.equal(u[:, :63], a[:, :63]) and torch.equal(u[:, 63], b[:, 63])
    assert torch.equal(v[:, :63], b[:, :63]) and torch.equal(v[:, 63], a[:, 63])
