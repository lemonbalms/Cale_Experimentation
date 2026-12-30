import json

import pytest

from experiments.cale import pivot_mixer as p


def test_confirmatory_pairs_cover_disjoint_item_sets_and_replay_is_untouched():
    seen = p.prev.pairs() + p.pairs()
    assert len({frozenset(x[:-1]) for x, _ in seen}) == len(seen) == 384
    assert len({frozenset(x) for row in seen for x in row}) == 768
    for j in range(3):
        for i, (words, frame) in enumerate(p.layout(j)):
            assert len(words) == 64 and frame == p.FRAMES[i % 4]
            assert all(
                x[:-1] == y[:-1] and {x[-1], y[-1]} == set(p.PANELS[i // 4])
                for x, y in zip(words[::2], words[1::2])
            )
    assert p.spec() == json.loads((p.ROOT / "pivot-mixer-inputs.json").read_text())


def test_rms_gate_and_raw_value_are_independently_swappable():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_mixer_gpu as m

    def state(value, scale, gate):
        return (
            t.full((1, 1, 4, 2), value),
            t.full((1, 1, 4, 1), scale),
            t.full((1, 1, 8), gate),
        )

    a = state(1.0, 1.0, 0.25)
    b = state(2.0, 3.0, 0.5)
    for mask in range(8):
        expected = (
            (2 if mask & 1 else 1)
            * (3 if mask & 2 else 1)
            * (0.5 if mask & 4 else 0.25)
        )
        assert (m.cross(a, b, t.zeros(8), mask) == expected).all()
        assert t.equal(
            m.cross(a, b, t.zeros(8), mask), m.cross(b, a, t.zeros(8), 7 ^ mask)
        )


def test_mirror_parameter_edits_leave_the_weight_untouched():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_mixer_gpu as m

    w = t.arange(16, dtype=t.float32).reshape(4, 4)
    saved = w.clone()
    edits = m.modifications(w)
    assert t.equal(w, saved) and set(edits) == set(p.EDIT)
    for name, v in edits.items():
        assert (v - w).norm() == w.norm()
        if name in ("left", "right"):
            assert ((v - w) * w).sum() == 0
    assert t.equal((edits["left"] + edits["right"]) / 2, w)
