"""Check reciprocal cue exchange, the RMS input of the gate and native undo."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_peach_gpu as gpu

path = gpu.path


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_own_cross_opposite_foreign_and_replay(dtype):
    torch.manual_seed(517)
    torch.set_num_threads(1)

    def matrix(*shape):
        return (0.35 * torch.randn(*shape)).to(dtype)

    w = matrix(8, 6)
    head = matrix(11, 8)
    weights = matrix(32), matrix(8, 32), matrix(32, 8)

    def context():
        r = {
            "mid": matrix(64, 6),
            "z": matrix(64, 32),
            "routed": matrix(64, 8),
            "gate": matrix(64, 1),
            "mlp_gain": matrix(64, 4),
        }
        r["write"] = path.mango.palm.write(
            r["routed"], path.column.project(r["mid"], w), r["gate"], r["mlp_gain"]
        )
        return r, matrix(64, 6)

    r, sw = context()
    prior, ps = context()
    saved = w.clone()
    backup = r["mid"].clone()

    def raw(h):
        return torch.nn.functional.linear(h, head)

    def actual(h):
        return path.mix.blend(*path.mix.parts(h, weights), weights[0])

    def rotate(a, b):
        return {"plus": a, "minus": b}, []

    donors = path.kiwi.donors(torch.tensor([32, 34] * 32))

    def trial(fn):
        return path.trace(
            r,
            sw,
            (prior, ps),
            donors,
            w,
            2,
            weights,
            head[[1, 3]],
            fn,
            raw,
            lambda x: x.tolist(),
            rotate,
            gpu.prior.peer,
        )

    z = trial(actual)
    assert z["scores"]["host"] == z["scores"]["original_live"]
    assert w.equal(saved) and r["mid"].equal(backup)
    a = path.scalars(r, sw, 2)
    b = path.scalars(prior, ps, 2)
    for mat in gpu.p.MATRICES:
        for key, values in {
            "own": a,
            "opposite": gpu.prior.peer(a),
            "cross": b,
            "return": a,
            "foreign": a[donors],
        }.items():
            item = z["records"][mat + "_" + key]
            assert item["values"] == values.tolist()
            assert item["minus"] == item["rows"]
            assert torch.tensor(item["plus"]).std(1).max() == 0
    with pytest.raises(ValueError, match="live mixer"):
        trial(lambda x: actual(x) + 0.5)


def test_fixed_gate_path_uses_no_recomputed_rms():
    torch.manual_seed(518)
    weights = torch.randn(32), torch.randn(8, 32), torch.randn(32, 8)
    before = path.mix.parts(torch.randn(4, 32), weights)
    after = path.mix.parts(torch.randn(4, 32) * 3, weights)
    grid = list(path.combinations(before, after, weights))
    assert len(grid) == 9
    for j, (v, r, g) in enumerate(grid[:8]):
        assert v.equal(after[0])
        assert r.equal((after if j & 1 else before)[1])
        assert g.equal(
            path.gate(
                (after if j & 2 else before)[0],
                (after if j & 4 else before)[1],
                weights,
            )
        )
    assert not grid[2][2].equal(grid[6][2])
    assert not grid[4][2].equal(grid[6][2])
