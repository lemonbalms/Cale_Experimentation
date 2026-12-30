"""Real tensor checks for precision boundaries, reversibility and transport."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_mango_gpu as gpu

p, path = gpu.p, gpu.path


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_all_endpoints_and_undo(dtype):
    torch.manual_seed(513)
    torch.set_num_threads(1)

    def mat(*shape):
        return (0.3 * torch.randn(*shape)).to(dtype)

    w = mat(8, 6)
    saved = w.clone()
    head = mat(11, 8)
    ids = [1, 3]
    r = {
        "z": mat(64, 32),
        "mid": mat(64, 6),
        "routed": mat(64, 8),
        "gate": mat(64, 1),
        "mlp_gain": mat(64, 4),
    }
    r["write"] = path.palm.write(
        r["routed"], path.column.project(r["mid"], w), r["gate"], r["mlp_gain"]
    )
    weights = mat(32), mat(8, 32), mat(32, 8)

    def actual(h):
        return path.mix.blend(*path.mix.parts(h, weights), weights[0])

    def read(v):
        return torch.nn.functional.linear(v, head)

    switch = mat(64)
    switch[0] = r["mid"][0, 2]

    def trial(mix):
        return path.trace(
            switch, w, 2, r, weights, head[ids], ids, mix, read, lambda z: z.tolist()
        )

    item = trial(actual)
    assert w.equal(saved)
    assert item["scores"]["host"] == item["scores"]["original_live"]
    for k in p.MATRICES:
        row = item["runs"][k]
        arr = torch.tensor(row["cube"], dtype=torch.float64)
        assert arr.shape == (64, 16, 2, 2)
        assert arr[0, :, 0].equal(arr[0, :, 1])
        predicted = torch.tensor(row["delta"], dtype=torch.float64)
        assert torch.allclose(
            arr[:, 15, 1] - arr[:, 15, 0], predicted, atol=1e-10, rtol=1e-10
        )
        assert arr[:, 8].to(dtype).tolist() == row["exact"]
        assert (arr[:, 8, 0] + predicted).to(dtype).tolist() == row["round"]
        for j, key in enumerate(("source", "frozen")):
            assert (
                arr[:, 0, j].tolist()
                == torch.tensor(item["scores"][k + "_" + key])[:, ids].tolist()
            )
        assert (arr[:, 0] != arr[:, 8]).any()
    with pytest.raises(ValueError, match="source"):
        trial(lambda x: actual(x) + 1)
    assert w.equal(saved)


def test_frozen_gate_and_rms_are_upstream_constants():
    x = torch.arange(1, 33, dtype=torch.float64).reshape(1, -1)
    scales = torch.zeros(32)
    origin = (
        None,
        torch.tensor([1.0, 0.5, 0.25, 0.125]).reshape(1, 1, 4, 1),
        torch.ones(1, 1, 32),
    )
    z = path.precise_mix(x, origin, scales)
    assert z[0, 0] == (1 + 9 / 2 + 17 / 4 + 25 / 8) / 4
    assert path.precise_mix(2 * x, origin, scales).equal(2 * z)
