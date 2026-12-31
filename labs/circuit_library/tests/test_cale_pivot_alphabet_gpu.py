"""Exercise the operator itself with real BF16 tensor shapes and private repairs."""

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file

from experiments.cale import pivot_alphabet_gpu as gpu
from experiments.cale import pivot_alphabet_weights as basis


def test_real_column_shape_restore_and_projection_subspaces(tmp_path):
    g = torch.Generator().manual_seed(664)
    w = torch.randn(2048, 4096, dtype=torch.bfloat16, generator=g)
    rows = torch.randn(58, 2048, dtype=torch.bfloat16, generator=g)
    path = tmp_path / "columns.safetensors"
    ops, m = basis.weights(w, rows, path)
    assert set(ops) == set(gpu.p.STATES)
    assert ops["restore"].equal(w)
    assert m["residual"] < 0.01 and m["onlyError"] < 0.01
    assert m["edits"]["cut"]["overlap"] == pytest.approx(1)
    assert m["edits"]["shift"]["overlap"] < 0.5
    for edit in gpu.p.STATES:
        for h in range(16):
            block = slice(256 * h, 256 * (h + 1))
            assert ops[edit][:, block].equal(w[:, block]) == (
                h != 7 or edit == "restore"
            )
    payload = load_file(str(path))
    payload["original"][0, 0] += 10
    save_file(payload, str(path))
    with pytest.raises(ValueError, match="repair"):
        basis.weights(w, rows, path)


def test_dependent_letter_directions_are_rejected():
    with pytest.raises(ValueError, match="basis"):
        basis.basis(torch.zeros(26, 100), torch.zeros(100, 256))


def test_perturbation_and_restore_are_compared_per_item(monkeypatch):
    monkeypatch.setattr(
        gpu.core.base, "project", lambda w, *items: torch.stack(items) @ w.T
    )
    heads = [torch.arange(64).float()[:, None] + k for k in range(16)]
    w = torch.ones(1, 1)
    ops = {edit: w * (n + 1) for n, edit in enumerate(gpu.p.STATES)}
    values, norms = gpu.projections(w, ops, heads)
    assert list(values) == list(gpu.p.NAMES)
    assert norms["restore"] == [0] * 64 and norms["cut"] == list(range(64))
    with pytest.raises(ValueError, match="restored operator"):
        gpu.projections(w, {**ops, "restore": w * 2}, heads)
