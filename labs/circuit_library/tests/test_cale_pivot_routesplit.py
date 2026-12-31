import json

import pytest

from experiments.cale import pivot_routesplit as p


def test_roles_across_new_cohorts():
    assert p.spec() == json.loads(
        (p.ROOT / "pivot-routesplit-inputs.json").read_bytes()
    )
    assert (
        len(set(json.loads((p.ROOT / "pivot-routesplit-tokens.json").read_bytes())))
        == 3
    )
    fresh = {frozenset(q) for s in p.stems() for q in p.panels(s)}
    assert len(fresh) == 3840 and fresh.isdisjoint(p.used()[2])
    assert p.N == 43 and len(p.stems()) == 768
    for j in range(3):
        assert p.words(j, 0) == p.prior.words(0, 0)
        for i in range(4):
            for n in (1, 4, 7):
                assert (
                    p.words(j, n + i * 9) == p.stems()[192 * i + j : 192 * (i + 1) : 3]
                )


def test_paths_are_proper_subsets_and_controls_matched():
    assert p.CALLS[-2:] == (2408, 3053)
    assert len(set(p.ARMS)) == len(p.ARMS) == 69
    assert len(p.PAIRS) == 16 and len(p.LESIONS) == 32
    for name, f in p.RULES.items():
        assert sum(f.values()) == 1 and "15" not in f
        assert f == p.prior.RULES[name]
        assert all(name + "." + s in p.ARMS for s in p.ROUTES + p.STAGES)


def test_both_route_factors_are_independently_switched(monkeypatch):
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_routesplit_gpu as g

    def make(x, i, w):
        x = t.tensor([[x]], dtype=t.float64)
        return {
            "x": x,
            "ids": t.tensor([[i]]),
            "w": t.tensor([[w]]),
            "res": x * 2,
            "gain": x * 0 + 1,
            "shared": x * 0,
        }

    def apply(_, x, idx, w):
        return x * idx * w

    monkeypatch.setattr(g.tally, "fixed", apply)
    bank = {k: make(j, j + 1, j + 2) for j, k in enumerate(p.RULES["heads"], 1)}
    for z in bank.values():
        z["routed"] = z["mlp"] = z["inject"] = g.routed(None, z)
        z["exit"] = z["mlp"] + z["res"]
    mixed = make(1 + 2 + 3 - 2 * 4, 8, 10)
    mixed["exit"] = mixed["res"] + g.routed(None, mixed)
    out = g.decompose(None, bank, "heads", mixed)
    assert out["fixed"].equal(mixed["exit"])
    assert out["fixed1"].equal(out["mix1"])
    assert out["expert"].equal(out["exit"])
    assert len({out[k].item() for k in ("expert", "fixed", "ids", "weights")}) == 4
    assert g.routed(None, bank["1"], mixed, "ids").item() == 4 * 8 * 6
    assert g.routed(None, bank["1"], mixed, "weights").item() == 4 * 5 * 10
    with pytest.raises(ValueError):
        g.combine(bank, {"15": 1}, "x")


def test_weights_restored_even_after_failure(tmp_path):
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_routesplit_gpu as g

    src = t.arange(1, 4097, dtype=t.float32)[None].to(t.bfloat16)
    saved, info = g.pair.archive(src, tmp_path / "slice")
    assert info["bytes"] == 512
    for k in p.PAIRS:
        w = src.clone()
        with pytest.raises(RuntimeError), g.pair.lesion(w, src, k, saved):
            j = int(k[1:]) * 128
            assert (w == 0).sum() == 256 and not w[:, j : j + 256].any()
            raise RuntimeError("simulate interruption")
        assert w.equal(src)
