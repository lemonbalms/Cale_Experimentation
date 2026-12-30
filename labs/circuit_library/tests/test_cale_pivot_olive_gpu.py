"""Exercise split projection, restoration, file provenance and exact comparison."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
study = pytest.importorskip("experiments.cale.pivot_olive_gpu")
m = study.mount


def test_separate_weights_reassemble_and_zero_is_a_real_interruption(tmp_path):
    torch.manual_seed(194)

    def layer(a, b):
        return torch.nn.Linear(a, b, bias=False, dtype=torch.bfloat16)

    expert = SimpleNamespace(
        gate_proj=layer(2048, 512), up_proj=layer(2048, 512), down_proj=layer(512, 2048)
    )
    ids = sorted(study.p.AC)
    sha, weights = m.artifact(tmp_path, 0, "BD", expert, ids)
    assert len(sha) == 64
    with pytest.raises(ValueError, match="fresh"):
        m.artifact(tmp_path, 0, "BD", expert, ids)
    (tmp_path / "ac-0.safetensors").write_bytes(
        (tmp_path / "bd-0.safetensors").read_bytes()
    )
    with pytest.raises(ValueError, match="digest"):
        m.artifact(tmp_path, 0, "AC", expert, ids)
    unit = m.Split(expert, ids, weights)
    assert (
        not unit.gate[ids].any()
        and not unit.up[ids].any()
        and not unit.down[:, ids].any()
    )
    x = torch.randn(8, 2048, dtype=torch.bfloat16)
    original = torch.nn.functional.silu(expert.gate_proj(x)) * expert.up_proj(x)
    y = expert.down_proj(original)
    unit.mode = "joint"
    assert unit(x).equal(y)
    unit.mode = "cut"
    cut = unit(x)
    assert not cut.equal(y)
    other = original.clone()
    other[:, ids] = 0
    assert cut.equal(expert.down_proj(other))
    unit.mode = "sum"
    assert unit(x).equal(cut + expert.down_proj(original - other))


def test_restore_identity_even_on_failure():
    base = object()
    mlp = SimpleNamespace(shared_expert=base)
    branch = SimpleNamespace()

    def fail():
        assert mlp.shared_expert is branch
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        m.measure(mlp, branch, fail, None, None, None, None)
    assert mlp.shared_expert is base and branch.mode is None


def test_all_logits_including_tail_of_vocabulary():
    x = torch.zeros((2, 2, 3))
    y = x.clone()
    y[0, 0, 0] = 1
    raw = torch.tensor([[3.0, 2.0, 1.0], [4.0, 3.0, 2.0]])
    z = raw.clone()
    z[0, -1] = 0
    z[1, 0] = 0
    rec = m.compare(x, y, raw, z)
    assert rec["scores"] == [False, False] and rec["changed"] == [False, True]
    assert rec["states"] == [False, True] and rec["last"] == [True, True]
    assert rec["error"] == [1.0, 4.0]


def test_bd_screen_both_endings_contribute():
    host = {"gate": torch.zeros(2, 1), "mid": torch.tensor([[2.0, 0.0], [0.0, 3.0]])}
    reader = torch.tensor([1.0, -1.0], dtype=torch.float64)
    assert study.rank(host, reader, torch.eye(2), torch.tensor([33, 35])) == [2.0, 3.0]
