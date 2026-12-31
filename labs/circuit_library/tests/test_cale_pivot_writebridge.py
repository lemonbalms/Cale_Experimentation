import json

import pytest

from experiments.cale import pivot_writebridge as p


def test_new_stems_and_tokens():
    assert p.spec() == json.loads(
        (p.ROOT / "pivot-writebridge-inputs.json").read_bytes()
    )
    assert (
        len(set(json.loads((p.ROOT / "pivot-writebridge-tokens.json").read_bytes())))
        == 3
    )
    new = {
        frozenset(q)
        for s in p.stems()
        for i in (0, 2)
        for q in p.w.diction.prev.variants(s)[i]
    }
    assert len(p.stems()) == 192 and new.isdisjoint(p.used()[2])


def test_edges_partition_the_two_position_suffix():
    assert len(p.CORE) == sum(map(len, p.GROUPS)) == 9
    assert len(p.MODES) == 48 and len(set(p.ARMS)) == len(p.ARMS) == 196
    assert p.CALLS[-4:] == (6464, 6336, 6464, 6336)
    assert p.GRID["m3"] == ("v62", "k61", "v61")
    assert len({frozenset(x) for x in (*p.GRID.values(), *p.SPLIT.values())}) == 44


def test_mixed_rows_leave_other_channels_untouched():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_writebridge_gpu as g

    x = t.zeros((1, 8192, 64), dtype=t.bfloat16)
    y = t.ones_like(x)
    a = t.zeros((1, 64, 32))
    b = t.ones_like(a[:, 61])
    for mode in (*p.GRID, *p.SPLIT):
        opposite = g.complement(mode)
        assert g.complement(opposite) == mode
        out, norm = g.mix(x, y, mode)
        rev, _ = g.mix(y, x, opposite)
        assert not out[:, :, :61].any() and not out[:, :2048, 61].any()
        assert out[:, :, 62:].equal(rev[:, :, 62:]) and out[:, 2048:, 61].equal(
            rev[:, 2048:, 61]
        )
        assert norm is None and not x.any() and y.all()
        for name, span, pos in (
            ("k61", slice(2048, 4096), 61),
            ("v61", slice(4096, None), 61),
            ("q62", slice(0, 2048), 62),
            ("k62", slice(2048, 4096), 62),
            ("v62", slice(4096, None), 62),
            ("end", slice(None), 63),
        ):
            assert (out[:, span, pos] == int(name in p.MODES[mode])).all()
        one, two = g.gates((a, a), (b, b), mode)
        assert one.equal(two) and one.sum().item() == 32 * int("rates" in p.MODES[mode])
        assert (one[:, 61] == int("rates" in p.MODES[mode])).all()
    assert g.mix(x, y, "undo")[0].equal(x)
    assert g.gates((a, a), (b, b), "undo")[0].equal(a)
    for mode, num in p.ROTATE.items():
        r, n = g.mix(x, y, mode)
        target, _ = g.mix(x, y, f"m{num}")
        assert n[0] == n[1] == target.sum(dtype=t.float64)
        assert (r.float() * target).sum() == 0
