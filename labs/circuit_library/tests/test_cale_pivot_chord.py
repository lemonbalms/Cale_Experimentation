import json

import pytest

from experiments.cale import pivot_chord as p


def test_target_not_used_for_axes():
    assert p.spec() == json.loads((p.ROOT / "pivot-chord-inputs.json").read_text())
    rows = p.pairs() + p.prev.pairs() + p.prev.prev.pairs()
    assert len({frozenset(x[:-1]) for x, y in rows}) == 864
    assert len({frozenset(x) for row in rows for x in row}) == 1728
    assert all(
        {x[-1], y[-1]} == set(p.PANELS[i // 96]) for i, (x, y) in enumerate(p.pairs())
    )


def test_composition_cancels_shared_letter_and_keeps_sign():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_chord_gpu as g

    j, b, d = t.eye(128, dtype=t.double)[:3]

    def unit(x):
        return x / x.norm()

    data = {"JB": unit(j - b).tolist(), "JD": unit(j - d).tolist()}
    u = g.predict(data)
    assert u.shape == (128, 1) and t.allclose(u[:, 0], unit(b - d))
    assert t.allclose(g.predict(dict(data, AC=d.tolist())), u)
    with pytest.raises(ValueError, match="degenerate"):
        g.predict(dict(data, JD=data["JB"]))
