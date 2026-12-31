"""Audit test/donor separation, exact scopes, and paired vs fixed interventions."""

import json

import pytest

from experiments.cale import pivot_relays as p


def test_freeze_disjoint_and_reorder():
    assert p.spec() == json.loads((p.ROOT / "pivot-relays-inputs.json").read_bytes())
    assert len(set(json.loads((p.ROOT / "pivot-relays-tokens.json").read_bytes()))) == 3
    assert p.SOURCE == (2, 3, 36, 37)
    assert len(p.ARMS) == len(set(p.ARMS)) == 30

    def sets(mod):
        return {
            frozenset(w)
            for a in mod.stems()
            for pair in mod.diction.prev.variants(a)
            for w in pair
        }

    seen = sets(p)
    assert len(seen) == 192 * 4 and seen.isdisjoint(sets(p.prev))
    assert all(set(p.LETTERS).isdisjoint(word) for word in seen)
    assert p.SITES["m15"] == tuple(range(58, 64))
    assert p.SITES["m3"] == p.PAIR
    for j in range(1, 15):
        a, b = p.SITES[f"m{j}"], p.SITES[f"m{j ^ 15}"]
        assert sorted(a + b) == list(range(58, 64))


def test_factorial_edits_and_no_access_to_other_prompt_for_mean():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_relays_gpu as g

    torch.manual_seed(745)
    for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
        x, y = torch.randn(2, 8, 64, 32, device=device).bfloat16()
        y[0] = 0
        d = torch.randn(2, 32, dtype=torch.float64, device=device)
        fixed, diag = g.modes(x, y, d)
        control, reverse = g.modes(y, x, -d)
        assert torch.equal(diag, reverse)
        assert torch.equal(control["sum"], x[:, [59, 60]])
        baseline, _ = g.modes(x, x, d)
        for k in ("mean", "negative", "swap", "rotation"):
            assert torch.equal(fixed[k], baseline[k])
        for k in p.ARMS[1:]:
            out = g.edit(
                x,
                y,
                k,
                {"same." + n: v for n, v in fixed.items()}
                | {"far." + n: v for n, v in fixed.items()},
            )
            for j in range(64):
                if k in p.FIXED and j in (59, 60):
                    target = fixed[k.split(".")[1]][:, j - 59]
                elif j in p.SITES.get(k, ()):
                    target = y[:, j]
                else:
                    target = x[:, j]
                assert torch.equal(out[:, j], target)
        assert torch.allclose(diag[:, 0], diag[:, 1].square() + diag[:, 2])
        assert torch.equal(fixed["sum"], y[:, [59, 60]])
