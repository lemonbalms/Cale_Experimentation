import pytest

from experiments.cale import pivot_midpoint as p


def test_new_test_pairs_are_absent_from_prior_panels_and_calibration():
    assert (
        p.frozen()["plan"]
        == "756fbae376291928f59fbedc35a380cabf8d4df01d990d0f90394d6820d0c821"
    )
    old, seen = p.history()
    assert len(p.I) == 16 and p.I["undo"] == 15
    assert p.samples()[0] == p.previous.samples()[0]
    for group in p.samples()[1:]:
        assert len(group) == 96
        for i, (a, b) in enumerate(group):
            assert a[:3] == b[:3] and a[-1] + b[-1] == p.PAIRS[i // 24]
            assert frozenset(a[:3]) not in seen
            seen.add(frozenset(a[:3]))
            for word in (a, b):
                assert len(set(word)) == 4 and frozenset(word) not in old
                old.add(frozenset(word))
    for j in range(3):
        assert p.metadata(j)["pairs"] == [group[j::3] for group in p.samples()[1:]]


def test_only_selected_heads_at_last_position_are_decomposed_and_recovered():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_midpoint_gpu as m

    t.manual_seed(344)
    x = t.randn(4, 3, 4096, dtype=t.bfloat16).repeat(16, 1, 1)
    x[::4, -1, 18 * 128] = 2**-28
    x[2::4, -1, 18 * 128] = 2
    row = {}
    edited = m.split((x,), row)[0]
    assert row["precision"]["pair"][0] > 0
    assert edited[:, :-1].equal(x[:, :-1])
    z = m.g.heads(m.g.pack(edited)[:, :, :, -1])
    assert z[0].equal(z[-1])
    a = z[0].float()
    for key, ids in p.BLOCKS.items():
        for mode, values in zip(
            p.MODES,
            (t.zeros_like(a), (a + a.flip(0)) / 2, (a - a.flip(0)) / 2, a.flip(0)),
            strict=True,
        ):
            want = z[0].clone()
            want[:, :, ids, :] = values[:, :, ids, :].bfloat16()
            assert z[p.I[key + "." + mode]].equal(want)
    w = t.randn(2048, 4096, dtype=t.bfloat16)
    raw = m.g.linear(edited, w)
    out = m.controls(raw, row)
    assert out[:, :-1].equal(raw[:, :-1]) and out[:52].equal(raw[:52])
    assert out[-4:].equal(out[:4]) and not out[52:60].equal(raw[52:60])
    assert row["endpoints"][0] == row["endpoints"][-1]
    assert row["layout"] == t.tensor(row["controls"][1])[..., :2].tolist()
    with pytest.raises(ValueError):
        m.split((edited,), {})
    with pytest.raises(ValueError):
        m.controls(out, {})


def test_swap_and_midpoint_preserve_opposite_pair_order():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_midpoint_gpu as m

    a = t.tensor([[1, 2, 4], [3, 6, -4]], dtype=t.bfloat16)
    (_, mid, delta, swap), recovered, audit = m.components(a)
    assert mid.equal(mid.flip(0)) and delta.equal(-delta.flip(0))
    assert (mid + delta).equal(a) and (mid - delta).equal(swap)
    assert a.equal(recovered) and audit == [0, 0, 6]
    with pytest.raises(ValueError):
        m.components(t.full_like(a, float("nan")))
