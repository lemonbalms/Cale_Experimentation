import json

import pytest

from experiments.cale import pivot_hinge as p


def test_unseen_all_three_panels():
    assert p.spec() == json.loads((p.ROOT / "pivot-hinge-inputs.json").read_text())
    pairs = p.pairs() + p.prev.pairs()
    assert len({frozenset(x[:-1]) for x, y in pairs}) == 576
    assert len({frozenset(x) for pair in pairs for x in pair}) == 1152


def test_frozen_projection_and_control_norms():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_hinge_gpu as g

    axes = t.eye(128, dtype=t.double)
    a = axes[3]
    b = 0.6 * a + 0.8 * axes[5]
    u = g.basis({"JB": a.tolist(), "JD": b.tolist()})
    w = t.randn(2048, 128, generator=t.Generator().manual_seed(19)).bfloat16()
    variants, stats = g.changes(w, u)
    assert not variants["all"].any()
    assert t.equal(variants["remove"] + variants["only"], w)
    assert not variants["remove"][:, [3, 5]].any()
    assert stats["axis_norm"]["remove"] < 1e-9
    assert all(
        abs(x - 1) < 0.01 and abs(y) < 0.01 for x, y in stats["geometry"].values()
    )
    with pytest.raises(ValueError, match="span"):
        g.basis({"JB": a.tolist(), "JD": a.tolist()})


def test_stored_block_requires_original_contents(tmp_path):
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_hinge_gpu as g

    w = t.zeros(2048, 4096, dtype=t.bfloat16)
    w[:, g.SL] = 1
    restore = g.archive(tmp_path, 0, w)
    w[:, g.SL] = 0
    assert (restore() == 1).all()
    g.save_file(
        {"block": w[:, g.SL].contiguous()}, str(tmp_path / "projection-0.safetensors")
    )
    with pytest.raises(ValueError, match="stored block"):
        restore()
