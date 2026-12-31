import json

import pytest

from experiments.cale import pivot_lagtap as p


def test_reserved_panels_and_arm_count():
    assert p.spec() == json.loads((p.ROOT / "pivot-lagtap-inputs.json").read_bytes())
    assert len(set(json.loads((p.ROOT / "pivot-lagtap-tokens.json").read_bytes()))) == 3
    new = {
        frozenset(q)
        for s in p.stems()
        for c in (0, 2)
        for q in p.w.diction.prev.variants(s)[c]
    }
    assert len(new) == 384 and new.isdisjoint(p.used()[2])
    assert len(set(p.ARMS)) == len(p.ARMS) == 88
    assert p.CALLS[34:] == (192, 192, 3136, 2880, 3136, 2880)


def test_exact_cut_scope_and_recovery_after_error(tmp_path):
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_lagtap_gpu as g

    t.manual_seed(771)
    orig = t.randn(8192, 1, 4, dtype=t.bfloat16)
    raw = g.arc.coefficients(orig).clone()
    path = tmp_path / g.arc.NAME
    path.write_bytes(t.stack((raw, -raw)).view(t.uint8).numpy().tobytes())
    digest = g.arc.digest(path)
    loaded = g.arc.load(path, digest)[0]
    assert loaded.equal(raw)
    w = orig.clone()
    for lag, scope, kind, _ in p.CUTS.values():
        with pytest.raises(ArithmeticError), g.edited(w, orig, lag, kind, loaded):
            target = orig.clone()
            if kind == "rotate":
                target[2048:, 0, 2] = g.rotate(raw)
            elif kind != "reload":
                start = 4096 if kind == "v" else 2048
                end = 4096 if kind == "k" else 8192
                target[start:end, 0, 3 - lag] = 0
            assert target.equal(w)
            left = t.zeros(2, 12, 64)
            right = t.ones_like(left)
            y = g.select(left, right, scope)
            assert y[:, :, 62].eq(int(scope != "rest")).all()
            assert y[:, :, :62].eq(int(scope != "row")).all()
            assert y[:, :, 63].eq(int(scope != "row")).all()
            raise ArithmeticError()
        assert w.equal(orig)
    path.write_bytes(bytes(g.arc.SIZE))
    with pytest.raises((ValueError, AssertionError, RuntimeError)):
        g.arc.load(path, digest)


def test_four_stream_history_is_lossless_and_detects_divergence():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_lagtap_gpu as g

    x = t.randn(8, 64, 4, 32, dtype=t.bfloat16)
    x[:, :40] = x[:1, :40].clone()
    pack = g.compact(x)
    assert g.expand(pack, "cpu").equal(x)
    other = x.clone()
    other[:, 58:] += 1
    y = g.compact(other, pack[:2])
    assert y[0] is pack[0] and y[1] is pack[1] and g.expand(y, "cpu").equal(other)
    other[1, 57] += 1
    with pytest.raises(ValueError):
        g.compact(other, pack[:2])
    x[1, 39] += 1
    with pytest.raises(ValueError):
        g.compact(x)


def test_one_step_change_in_a_depthwise_filter():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_lagtap_gpu as g

    op = t.nn.Conv1d(
        8192, 8192, 4, padding=3, groups=8192, bias=False, dtype=t.bfloat16
    )
    with t.no_grad():
        op.weight.fill_(1)
        a = t.zeros(1, 8192, 64, dtype=t.bfloat16)
        b = a.clone()
        b[:, :, 61] = 1

        def fn(mod, x, *args):
            return mod(x)[:, :, :64]

        def row(x):
            return {
                "input": x,
                "pre": x[:, :, -3:],
                "rates": [t.zeros(1, 3)],
                "fed": fn(op, x)[:, :, -3:],
                "opts": {},
            }

        ref = op.weight.clone()
        counts = g.audit(
            op, fn, 36, (row(a), row(b)), ref, g.arc.coefficients(ref).clone()
        )
        assert [q[0][0] for q in counts] == [2048, 2048, 0, 2048, 2048, 2048]
        assert [q[1][0] for q in counts] == [4096, 4096, 0, 4096, 4096, 4096]
        assert op.weight.equal(ref)
