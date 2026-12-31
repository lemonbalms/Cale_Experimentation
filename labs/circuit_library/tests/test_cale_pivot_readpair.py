import json

import pytest

from experiments.cale import pivot_readpair as p


def test_disjoint_stems_and_contrasts():
    assert p.spec() == json.loads((p.ROOT / "pivot-readpair-inputs.json").read_bytes())
    assert (
        len(set(json.loads((p.ROOT / "pivot-readpair-tokens.json").read_bytes()))) == 3
    )
    new = {frozenset(w) for s in p.stems() for w in p.panels(s)}
    assert len(new) == 960 and new.isdisjoint(p.used()[2])


def test_plan_covers_all_heads_without_overlap():
    assert len(set(p.ARMS)) == len(p.ARMS) == 121
    assert p.CALLS[38:] == (2070, 1230)
    assert [j for i, t in p.PAIRS.values() for j in range(i, t)] == list(range(32))
    assert p.SETS["p2"] == (2, 4)


def test_real_weight_restore_and_last_read(tmp_path):
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_readpair_gpu as g

    a = t.arange(4096).reshape(1, 32, 128).float()
    b = -a
    for k, (i, j) in p.SETS.items():
        x, y = g.splice(a, b, k), g.splice(b, a, k)
        assert (x[:, i:j] == b[:, i:j]).all()
        assert g.splice(x, y, k).equal(a)
    w = t.randn(5, 4096).bfloat16()
    source = w.clone()
    f = tmp_path / "p2.bf16"
    stored, h = g.archive(w, f)
    assert h["bytes"] == 5 * 256 * 2 and stored.equal(w[:, 256:512])
    with pytest.raises(FileExistsError):
        g.archive(w, f)
    for k, (i, j) in p.EDIT.items():
        with (
            pytest.raises(RuntimeError, match="intentional"),
            g.lesion(w, source, k, stored),
        ):
            if k == "swap":
                assert w[:, 256:384].equal(source[:, 384:512])
                assert w[:, 384:512].equal(source[:, 256:384])
            else:
                assert not w[:, i * 128 : j * 128].any()
            assert w[:, : 128 * i].equal(source[:, : 128 * i])
            assert w[:, 128 * j :].equal(source[:, 128 * j :])
            raise RuntimeError("intentional")
        assert w.equal(source)
    assert g.changed(g.changed(a.flatten(1), "swap"), "swap").equal(a.flatten(1))
