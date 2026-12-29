"""Check that locating first divergence stops when later layers already have unequal inputs."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import companions_gpu as g


def test_first_change_excludes_later_unequal_inputs(monkeypatch):
    base = torch.zeros((8, 95, 2))
    inputs = torch.zeros((8, 95), dtype=torch.long)
    batches = {name: {"h": base.clone(), "x": inputs.clone()} for name in g.c.MODES}
    for k in ("03", "33"):
        batches[k]["x"][2, 6] = 1

    def run(layer, b, h):
        z = h.clone()
        if layer >= 1 and b["x"][2, 6]:
            z[0, -1, 0] += 2
        return z

    def read(layer, b, h):
        z = run(layer, b, h)
        return z, {
            key: (z if key in ("expert_out", "out") else h) for key in g.c.PROBES
        }

    monkeypatch.setattr(g.st, "forward", run)
    monkeypatch.setattr(g.tandem_gpu, "probe", read)
    recorded = {}
    g.step(0, batches, 0, recorded)
    assert not recorded
    for i in (1, 2):
        g.step(i, batches, i, recorded)
        assert set(recorded) == {"0", "3"}
        for entry in recorded.values():
            assert entry["layer"] == 1
            assert set(entry["changed"]) == {"expert_out", "out"}
            assert entry["changed"]["out"] == {"positions": [-1], "peak": 2.0}
    assert batches["33"]["h"][0, -1, 0] == 4
    with pytest.raises(ValueError, match="early drift"):
        g.step(3, batches, 3, {})
