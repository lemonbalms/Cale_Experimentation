"""Check held-out allocation, row isolation, and paired operand restoration."""

import json

import pytest

from experiments.cale import pivot_willow as p


def test_unseen_lists_and_calibration_identity(tmp_path):
    assert p.spec() == json.loads((p.ROOT / "pivot-willow-inputs.json").read_bytes())
    _, edits, groups = p.selection()
    assert groups["one"] == [404] and groups["other"] == [501]
    assert (
        groups["one"] + groups["seven"] == groups["eight"]
        and len(set(groups["eight"])) == 8
    )
    assert all(
        len(rows) == 2 and all(len(v) == 2048 for v in rows) for rows in edits.values()
    )
    (tmp_path / "pivot-birch.json").write_bytes(
        (p.ROOT / "pivot-birch.json").read_bytes() + b" "
    )
    (tmp_path / "pivot-spruce.json").write_bytes(
        (p.ROOT / "pivot-spruce.json").read_bytes()
    )
    with pytest.raises(ValueError, match="locked"):
        p.selection(tmp_path)
    seen, full, middle = p.history()
    assert len({frozenset(a[1:5]) for a, b in p.pairs()}) == 96
    for a, b in p.pairs():
        assert a[:-1] == b[:-1] and a[-1] != b[-1]
        for w in (a, b):
            assert frozenset(w[1:5]) not in middle and frozenset(w) not in full
            assert frozenset(w[:-1]) not in seen and frozenset(w[1:]) not in seen


def test_recover_even_when_joint_projection_raises():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_willow_gpu as m

    gate, up = (torch.nn.Linear(4, 5, bias=False) for _ in range(2))
    before = [x.weight.clone() for x in (gate, up)]
    with (
        pytest.raises(RuntimeError),
        m.change(gate, 1, torch.ones(4)),
        m.change(up, 3, torch.zeros(4)),
    ):
        assert gate.weight[1].eq(1).all() and not up.weight[3].count_nonzero()
        assert gate.weight[3].equal(before[0][3])
        raise RuntimeError
    assert gate.weight.equal(before[0]) and up.weight.equal(before[1])


def test_joint_projection_recomputes_full_matrix_and_recovers():
    torch = pytest.importorskip("torch")
    from unittest.mock import patch

    from experiments.cale import pivot_willow_gpu as m

    class Branch(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = torch.nn.Linear(4, 8, bias=False)
            self.up_proj = torch.nn.Linear(4, 8, bias=False)
            self.down_proj = torch.nn.Linear(8, 6, bias=False)
            self.act_fn = torch.nn.ReLU()

        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    with (
        torch.no_grad(),
        patch.object(p, "TARGET", 3),
        patch.object(m.s, "project", m.projection),
    ):
        h = Branch()
        x = torch.ones(64, 4)
        act = h.act_fn(m.projection(h.gate_proj, x))
        up = m.projection(h.up_proj, x)
        b = {
            "mid": act * up,
            "act": act,
            "up": up,
            "routed": torch.zeros(64, 6),
            "gate": torch.zeros(64, 1),
            "res": torch.zeros(64, 24),
            "gain": torch.ones(64, 4),
            "shared": m.projection(h, x),
        }
        cells = {}
        edits = {k: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]] for k in p.MODES}
        observed, gram = m.edited(h, x, b, edits, cells)
        assert observed["shield"] != observed["original"] and gram[0][0][
            0
        ] == pytest.approx(1)
        assert m.projection(h, x).equal(b["shared"])
        assert set(cells) == {"zero", *p.WEIGHT}
