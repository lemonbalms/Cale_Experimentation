"""Verify standalone vector, history membership, incoming errors and controls."""

import json

import numpy as np
import pytest

from experiments.cale import pivot_initials_replay as h

c = h.c


def test_precommitted_source_is_disjoint_in_all_three_dimensions():
    assert c.TRAIN == (1, 5, 9, 13)
    assert len(c.HISTORY) == len(set(c.HISTORY)) == 16
    assert all(
        c.p.prev.ROWS[i][0] == 0 and c.p.prev.ROWS[i][1] % 4 == 1 for i in c.TRAIN
    )
    assert all(
        c.layout(*key)[0].part == 1 and c.layout(*key)[1] % 4 == 2 for key in c.HISTORY
    )
    assert len(set(c.ARMS)) == len(c.ARMS) == 16


def test_control_matches_norm_and_sum_reaches_actual_donor():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_initials_replay_gpu as g

    torch.manual_seed(743)
    x, y = torch.randint(-20, 20, (2, 64, 64, 16)).double() / 8
    m = torch.zeros(2, 16, dtype=torch.float64)
    m[:, :2] = 1
    out = g.modes(x, y, m)
    a = x[:, g.g.LOC]
    assert torch.allclose(out["mean"], a + m) and torch.allclose(out["negative"], a - m)
    assert torch.allclose(
        (out["rotation"] - a).flatten(1).norm(dim=1), m.norm().expand(64)
    )
    assert torch.allclose(out["mean"], g.modes(x, x, m)["mean"])
    assert torch.equal(out["sum"], y[:, g.g.LOC])
    assert torch.allclose(out["axis"] + out["rest"] - a, out["sum"])


def test_reassembly_is_exact_at_zero_and_at_widely_separated_scales():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_initials_replay_gpu as g

    torch.manual_seed(744)
    for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
        x = torch.randn(16, 64, 64, device=device).bfloat16()
        y = torch.zeros_like(x)
        y[8:, :, ::2] = 2.0**-90
        m = torch.randn(2, 64, device=device, dtype=torch.float64)
        audit = {}
        rec = g.modes(x, y, m, audit)
        assert audit["different"] > audit["zero"] > 0
        assert torch.equal(rec["sum"], y[:, g.g.LOC])
        assert torch.equal(g.modes(y, x, -m)["sum"], x[:, g.g.LOC])


def example():
    y = np.zeros((2, len(c.ARMS), 768, 13))
    y[..., 3] = 36
    y[..., 0] = y[..., 5] = 12
    y[..., 6] = 9
    y[..., 8] = 1
    for i, k in enumerate(c.ARMS):
        for side in range(2):
            flip = k in ("late", "sum", "mean", "axis")
            y[side, i, :, 9 + int(bool(side) ^ flip)] = 4
            if flip == bool(side):
                y[side, i, :10, 3] = 52
                y[side, i, :10, 5] = 15
                y[side, i, :10, 7] = 1
            else:
                y[side, i, 10:13, 3] = 34
                y[side, i, 10:13, 5] = 15
                y[side, i, 10:13, 7] = 1
    return y


def test_mask_applies_to_origin_and_donor_with_identical_placement_order():
    y = example()
    m = np.arange(768) >= 2
    row = h.summarize(y, m)
    assert row["n"] == 766
    for side in row["sides"]:
        assert side["mean"] and side["axis"]
        assert side["values"]["late"]["mean"] == 1
        assert side["values"]["late"]["negative"] == 0
        assert side["choices"]["donor"]["changes"] == 11
    a = row["sides"][0]["choices"]
    assert a["donor"]["oldCorrect"] == 8 and a["donor"]["C"] == 3
    assert a["native"]["U"] == 8
    y[:, c.ARMS.index("rotation")] = y[:, c.ARMS.index("mean")]
    assert not h.summarize(y, m)["sides"][1]["mean"]


def test_vector_and_historical_winners():
    file = c.ROOT / "pivot-initials-replay.json"
    if not file.exists():
        pytest.skip("private evidence")
    doc = json.loads(file.read_bytes())
    vec, meta = c.load(c.ROOT)
    assert meta == doc["direction"]
    sources = []
    for j in range(3):
        a = np.load(c.ROOT / f"pivot-738/directions-{j}.npy", allow_pickle=False)
        sources.extend(a[[1, 5, 9, 13]])
    assert np.array_equal(vec, sum(sources) / 12)
    raw = [
        json.loads((c.ROOT / f"pivot-743/chain-{j}.json").read_bytes())
        for j in range(3)
    ]
    for seq, mask in (("absent", True), ("all", False)):
        pools = []
        for cohort in range(4):
            rows = []
            for t in range(cohort * 4, cohort * 4 + 4):
                panel, n = c.layout(*c.HISTORY[t])
                for j in range(3):
                    z = np.asarray(
                        [r["scores"] for r in raw[j]["rows"][2 * t : 2 * t + 2]]
                    ).transpose(2, 0, 1, 3)
                    words = [w for pair in panel.words(n)[j::3] for w in pair]
                    rows.extend(
                        [
                            a
                            for a, word in zip(z, words, strict=True)
                            if not mask or "U" not in word
                        ]
                    )
            pools.append(rows)
        for data, group in zip(
            [*pools, [row for items in pools for row in items]],
            [*doc[seq]["groups"], doc[seq]["pooled"]],
            strict=True,
        ):
            assert len(data) == group["n"]
            z = np.asarray(data)
            unique = z[..., 5] > z[..., 6]
            winner = np.where(unique, z[..., 3], -1)
            for s, side in enumerate(group["sides"]):
                old = winner[:, s, 0]
                for i, k in enumerate(c.ARMS):
                    t = winner[:, s, i]
                    r = side["choices"][k]
                    assert (t == 52).sum() == r["U"] and (t == 34).sum() == r["C"]
                    assert (t == -1).sum() == r["ties"]
                    assert ((old == 52) & (t == 52)).sum() == r["kept"]
                    assert ((old != 52) & (t == 52)).sum() == r["newU"]
                    assert ((old == 52) & (z[:, s, i, 0] > z[:, s, i, 6])).sum() == r[
                        "oldCorrect"
                    ]
                    assert ((old == 52) & (t == 34)).sum() == r["oldToC"]
                    assert (z[:, s, i, 0] > z[:, s, i, 6]).sum() == r["won"]
                    gap = z[..., 9] - z[..., 10]
                    for label, goal in (
                        ("late", gap[:, s, c.ARMS.index("late")]),
                        ("donor", gap[:, 1 - s, 0]),
                    ):
                        val = (
                            1
                            - ((gap[:, s, i] - goal) ** 2).sum()
                            / ((gap[:, s, 0] - goal) ** 2).sum()
                        )
                        # Compare the independently computed score at the JSON writer's precision.
                        assert float(format(val, ".11g")) == side["values"][label][k]
