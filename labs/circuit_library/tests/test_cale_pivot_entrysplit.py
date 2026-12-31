import json

import pytest

from experiments.cale import pivot_entrysplit as p


def test_new_stems_and_tokens():
    assert p.spec() == json.loads(
        (p.ROOT / "pivot-entrysplit-inputs.json").read_bytes()
    )
    assert (
        len(set(json.loads((p.ROOT / "pivot-entrysplit-tokens.json").read_bytes())))
        == 3
    )
    new = {
        frozenset(q)
        for s in p.stems()
        for i in (0, 2)
        for q in p.w.diction.prev.variants(s)[i]
    }
    assert len(p.stems()) == 192 and new.isdisjoint(p.used()[2])


def test_grid_and_conditional_rotations():
    assert len(p.MODES) == 41 and len(set(p.ARMS)) == 168
    assert p.CALLS[-4:] == (5568, 5440, 5568, 5440)
    assert p.GRID["m7"] == ("v62", "k61", "v61", "early62")
    assert p.GRID["m11"] == ("v62", "k61", "v61", "early63")
    for i in range(32):
        assert p.CORE - set(p.GRID[f"m{i}"]) == set(p.GRID[f"m{31 - i}"])
    assert set(p.ENTRY).isdisjoint(p.ROTATE)


def test_rotate_only_the_requested_entry_preserving_actual_writes():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_entrysplit_gpu as g

    x = t.zeros(2, 64, 8)
    y = x.clone()
    y[:, 61:] = t.arange(24).reshape(3, 8)
    a = t.zeros(1, 8192, 64)
    b = t.ones_like(a)
    log = {"norms": []}
    for name, edges in p.MODES.items():
        expected = x[:, 62:].clone()
        v = g.initial(x, y, name, edges, log)
        for i, key in enumerate(("early62", "early63")):
            if key not in edges or name == "undo":
                continue
            z = y[:, 62 + i]
            if name in p.ENTRY:
                z = t.stack((-z[:, 1::2], z[:, ::2]), -1).flatten(1)
            expected[:, i] = z
        assert v.equal(expected)
        if name in p.ENTRY:
            z, h = g.w.mix(a, b, name, p)
            assert h is None and z.equal(g.w.mix(a, b, "m" + str(p.ENTRY[name]), p)[0])
    assert len(log["norms"]) == 8 and all(u == v > 0 for u, v in log["norms"])
    assert not x.any() and y[:, :61].equal(x[:, :61])
    y[:, 60] = 1
    with pytest.raises(ValueError):
        g.initial(x, y, "m4", p.GRID["m4"], log)
