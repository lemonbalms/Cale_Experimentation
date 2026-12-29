"""Check both donors at actual token offsets, without loading Qwen or using a GPU."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import recombine_gpu as g


def hidden():
    x = torch.randn(8, 94, 64, generator=torch.Generator().manual_seed(209)).bfloat16()
    ix = torch.arange(8)
    x[:, :-40] = x[ix & 4, :-40]
    x[:, -40:-26] = x[ix & 5, -40:-26]
    return x


def test_future_invariance_is_stratified_by_query_and_side():
    x = hidden()
    g.causal_prefix(x)
    for index, position in ((1, -41), (2, -27)):
        z = x.clone()
        z[index, position] += 1
        with pytest.raises(ValueError, match="future label"):
            g.causal_prefix(z)


def test_every_crossover_changes_only_two_declared_letters():
    x = hidden()
    original = x.clone()
    for donor, mask in (("aligned", 3), ("cross", 7), ("cue", 4)):
        mate = x[torch.arange(8) ^ mask]
        for side in g.p.SIDES:
            where = g.p.positions(side)
            log = {}
            for name, z in g.edits(x, where, donor, log).items():
                pos = where["other" if name == "other" else "target"]
                if name in ("edit", "other"):
                    assert torch.equal(z[:, pos], mate[:, pos])
                else:
                    assert log["edit"]["error"] <= 1e-9
                    moved = (z[:, pos].double() - x[:, pos].double()).norm(dim=-1)
                    ref = (mate[:, pos].double() - x[:, pos].double()).norm(dim=-1)
                    torch.testing.assert_close(moved, ref, rtol=1e-9, atol=1e-12)
                z[:, pos] = x[:, pos]
                assert torch.equal(z, original)
    assert torch.equal(x, original)


def test_block_keep_replay_and_homologous_equality(monkeypatch):
    def forward(layer, b, x):
        # Deliberately let an edit affect the prefix to test the lock control.
        return (x.float() + x.float().sum(1, keepdim=True) / 10).bfloat16()

    monkeypatch.setattr(g.st, "forward", forward)
    x = hidden()
    for donor in g.p.DONORS:
        sides = []
        for side in g.p.SIDES:
            pos = g.p.positions(side)
            base, arms, log = g.initial(None, None, x, pos, donor)
            sides.append(arms)
            assert torch.equal(base, forward(None, None, x))
            assert len(arms) == 26 and set(log) == {"live", "lock", "edit"}
            for mode in ("live.", "lock."):
                assert torch.equal(base, arms[mode + "revert"])
                assert torch.equal(arms[mode + "rescue"], arms[mode + "edit"])
                assert torch.equal(
                    arms[mode + "block"][:, pos["target"]], base[:, pos["target"]]
                )
                assert torch.equal(
                    arms[mode + "keep"][:, pos["target"]],
                    arms[mode + "edit"][:, pos["target"]],
                )
            assert torch.equal(
                arms["lock.edit"][:, : pos["target"][0]], base[:, : pos["target"][0]]
            )
        for a, b in (sides, sides[::-1]):
            for mode in ("live.", "lock."):
                assert torch.equal(a[mode + "edit"], b[mode + "other"])


def test_gate_cannot_skip_the_second_cohort(tmp_path):
    (tmp_path / "recombine-native.json").write_text('{"208":{"pass":true}}')
    with pytest.raises(ValueError, match="missing cohort"):
        g.gate(tmp_path)
