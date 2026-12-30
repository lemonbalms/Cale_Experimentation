import pytest

from experiments.cale import pivot_split_replay as plan


def test_replay_keeps_initial_plan_and_both_samples():
    for job in range(3):
        spec = plan.Study().metadata(job)
        assert spec.pop("audit") == plan.p.lab_plan.digest(plan.AUDIT)
        assert spec == plan.p.Study("exchange").metadata(job)


def test_reread_uses_written_outputs_without_changing_intervention(monkeypatch):
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_split_replay_gpu as run

    data = t.randn(64, 2, 2048).bfloat16()
    before = data.clone()
    monkeypatch.setattr(run, "original", lambda *args: data)
    row = {}
    changed = run.replay((), None, {}, row)
    assert changed is data and before.equal(changed)
    z = run.e.g.pack(before)[:, :, :, -1].float()
    a = t.tensor(row["layout"])
    assert a.shape == (2, 2, 2, 2)
    assert a[..., 0].equal((z[2] - z[0]).norm(dim=-1).expand(2, 2, 2))
    assert a[..., 1].equal((z[7:9] - z[0]).norm(dim=-1))
