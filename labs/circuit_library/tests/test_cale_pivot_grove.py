"""Independent list history, pairing, and orientation checks."""

import json

import pytest

from experiments.cale import pivot_grove as p


def test_held_out_and_matched():
    assert p.spec() == json.loads((p.ROOT / "pivot-grove-inputs.json").read_bytes())
    seen, full, mid = p.history()
    rows = p.pairs()
    assert len(rows) == 288
    for i in range(96):
        bd, ac, prime = rows[i::96]
        assert bd[0][:5] == ac[0][:5] and not set(bd[0][:5]) & set("ABCD")
        assert prime[0][0] == "BD"[i % 2] and [w[1:] for w in ac] == [
            w[1:] for w in prime
        ]
        assert frozenset(bd[0][1:5]) not in mid
        mid.add(frozenset(bd[0][1:5]))
        for pair, panel in zip((bd, ac, prime), p.PANELS, strict=True):
            assert pair[0][:5] == pair[1][:5] and {x[5] for x in pair} == set(panel)
            assert panel.index(pair[0][5]) == "BD".index(bd[0][5])
            for w in pair:
                assert len(set(w)) == 6 and frozenset(w) not in full
                full.add(frozenset(w))
                assert all(frozenset(q) not in seen for q in (w[:5], w[1:]))


def test_intervened_value_times_gain_at_each_corner():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_grove_gpu as worker

    assert worker.g.s.base.cube.prior is worker.w.prior
    a = {
        "shared": torch.tensor([[1.0, 2.0]]),
        "gate": torch.tensor([[0.0]]),
        "gain": torch.tensor([[1.0, 2.0, 3.0, 4.0]]),
    }
    b = {
        "shared": torch.tensor([[3.0, 9.0]]),
        "gate": torch.tensor([[1.0]]),
        "gain": torch.tensor([[4.0, 3.0, 2.0, 1.0]]),
        "res": torch.arange(8.0)[None],
    }
    routed = {
        (x, y): torch.tensor([[x * 2.0, y * 3.0]]) for x in range(2) for y in range(2)
    }
    bank = worker.assemble(a, b, routed, True)
    assert tuple(bank) == p.CORNERS + p.DETAIL
    for m in range(16):
        z = b if m & 4 else a
        gains = b if m & 8 else a
        value = (
            routed[int(bool(m & 1)), int(bool(m & 2))]
            + z["shared"] * z["gate"].sigmoid()
        )
        assert bank[str(m)].equal(
            b["res"] + torch.cat([value * k for k in gains["gain"][0]], 1)
        )
    for j in range(4):
        expected = bank["15"].clone()
        expected[:, j * 2 : j * 2 + 2] = bank["7"][:, j * 2 : j * 2 + 2]
        assert bank[f"gain_{j}"].equal(expected)
    assert not bank["shared_gate"].equal(bank["shared_value"])


@pytest.mark.parametrize("panel,idx", [("BD", 33), ("AC", 32)])
def test_fixed_dose_for_both_letter_orders(panel, idx):
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_grove_gpu as worker

    ids = torch.tensor([idx, idx + 2, idx + 2, idx] * 16)
    x = torch.zeros(64, 8192, dtype=torch.bfloat16)
    x[:, 0] = torch.arange(64)
    u = torch.eye(1, 8192, dtype=torch.float64)[0]
    arms, record = worker.movement(x, u, ids, panel)
    assert tuple(arms) == p.ARMS and arms["core"].equal(arms[p.FULL])
    assert record["projected"]["36"] == [36] * 64
    assert (arms["36"][:, 0] - x[:, 0]).equal((ids - idx - 1) * 36)
