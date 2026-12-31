"""Check disjoint sets, token geometry, direction and complementary gates."""

import json

import pytest

from experiments.cale import pivot_initials as p


def test_design_is_sealed_and_all_four_candidates_are_absent():
    assert p.spec() == json.loads((p.ROOT / "pivot-initials-inputs.json").read_bytes())

    def letters(mod):
        return {
            frozenset(w)
            for row in (0, 8, 12, 20)
            for ws in mod.Panel(0).words(row)
            for w in ws
        }

    a = letters(p)
    assert len(a) == 384 and not a.intersection(letters(p.prev))
    assert all(len(x) == 6 and x.isdisjoint(p.LETTERS) for x in a)
    assert len(set(p.ARMS)) == len(p.ARMS) == 23
    assert len(set(p.ROWS)) == len(p.ROWS) == 64
    assert len(p.CALLS) == 40 and p.CALLS[-1] == 64 * 25
    for i, (c, n, u) in enumerate(p.ROWS):
        assert p.ROWS[i ^ 1] == (c, n, 1 - u)
        k, m, r = p.ROWS[i ^ 62]
        assert (k, r) == (1 - c, u)
        assert all(
            x != y
            for x, y in zip(p.Panel(c).indices(n), p.Panel(k).indices(m), strict=True)
        )


def test_compact_states_and_complement():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_initials_gpu as g

    x = torch.randn(5, 64, 8)
    x[:, :40] = x[0, :40].clone()
    y = x.clone()
    y[:, 31:] += 1
    for k in p.START:
        start = g.startpos(k)
        t = g.edit(x, y, k, {})
        assert g.expand(g.compress(t, start), x, start, "cpu").equal(t)
        if k.startswith("word"):
            a = g.edit(y, x, k, {})
            assert a[:, :32].equal(x[:, :32]) and a[:, 32:].equal(y[:, 32:])
        else:
            assert t[:, :start].equal(x[:, :start])
    assert torch.equal(g.expand(g.compress(x), device="cpu"), x)
    x[1, 34, 1] = x[0, 34, 1] + 1
    with pytest.raises((RuntimeError, ValueError, AssertionError)):
        g.compress(x)


def test_reverse_projection_and_out_of_block_mean():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_initials_gpu as g

    torch.manual_seed(738)
    x, y = torch.randn(2, 8, 64, 16, dtype=torch.float64)
    means = g.collect([{"states": {"clean": z}} for z in (x, y, y, x)])
    assert torch.allclose(means[0], -means[1])
    d = torch.randn(2, 16, dtype=torch.float64)
    a, info = g.split(x, y, d)
    b, t = g.split(y, x, -d)
    assert torch.allclose(t, info)
    assert torch.allclose(a["axis"], b["rest"])
    assert torch.allclose(b["axis"], a["rest"])
    assert torch.allclose(a["mean"], x[:, g.LOC] + d)
    assert torch.allclose(a["mean"], g.split(x, x, d)[0]["mean"])
    for arm in ("axis", "rotation"):
        assert torch.allclose(
            (a[arm] - x[:, g.LOC]).flatten(1).norm(dim=1), info[:, 1].abs()
        )
    assert torch.allclose(info[:, 0], info[:, 1].square() + info[:, 2])
