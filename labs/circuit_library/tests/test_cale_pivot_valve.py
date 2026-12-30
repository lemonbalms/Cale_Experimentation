import json

import pytest

from experiments.cale import pivot_valve as p


def test_disjoint_stream_gain_pairs_with_matching_reference():
    rows = p.pairs() + p.prev.pairs() + p.prev.prev.pairs()
    assert len({frozenset(x[:-1]) for x, _ in rows}) == len(rows) == 576
    assert len({frozenset(x) for row in rows for x in row}) == 1152
    assert json.loads((p.ROOT / "pivot-valve-inputs.json").read_text()) == p.spec()
    assert p.prev.prev.prev.WEIGHTS


def test_only_two_rows_change_and_controls_have_matching_dose():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_valve_gpu as g

    w = t.randn((4, 8192), generator=t.Generator().manual_seed(4822)).bfloat16()
    saved = w.clone()
    edits, stats = g.changes(w)
    assert stats["swap"] == pytest.approx([1, 1])
    assert set(edits) == set(p.EDITS)
    assert edits["swap"][1].equal(saved[3])
    assert edits["equal"][1].equal(edits["equal"][3])
    assert w.equal(saved)
    for x in edits.values():
        assert x[::2].equal(w[::2])


def test_different_carries_can_separate_two_identical_writes():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_valve_gpu as g

    class Toy:
        start = t.tensor([[0.0, 256.0, 0.0, 0.0]], dtype=t.bfloat16)

        def operands(self, pin, start):
            return [t.zeros_like(self.start)] * 4

    s = [t.tensor([[v]], dtype=t.bfloat16) for v in (0.0, 1.0)]
    gain = t.ones(1, 4, dtype=t.bfloat16)
    write, final = g.trajectory(Toy(), 0, 0, s, gain)
    assert write[1][0, 1] == write[1][0, 3]
    assert (final[1] - final[0]).tolist() == [[1.0, 0.0, 1.0, 1.0]]
    _, restored = g.trajectory(Toy(), 0, 15, s, gain)
    assert restored[0].equal(final[1]) and restored[1].equal(final[0])
