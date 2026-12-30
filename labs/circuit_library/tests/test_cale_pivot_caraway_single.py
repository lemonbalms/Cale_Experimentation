import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file

from experiments.cale import pivot_caraway_single as s


def test_standalone_reader_separates_b_and_abstains_on_the_threshold(tmp_path):
    f = tmp_path / "probe.safetensors"
    w = torch.zeros(2048, dtype=torch.bfloat16)
    w[3] = 2
    save_file({"up": w, "threshold": torch.tensor([0.5], dtype=torch.float64)}, str(f))
    read = s.restore(f, s.sha(f))
    x = torch.zeros((3, 2048), dtype=torch.bfloat16)
    x[:, 3] = torch.tensor([0.0, 0.25, 0.5])
    assert read(x).tolist() == [-1, 0, 1]
    with pytest.raises(ValueError, match="digest"):
        s.restore(f, "0" * 64)
    with pytest.raises(ValueError, match="input"):
        read(x[:, :100])
    with pytest.raises(ValueError, match="input"):
        read(x.float() + float("nan"))


def test_standalone_reader_rejects_auxiliary_weights_and_invalid_precision(tmp_path):
    f = tmp_path / "bad.safetensors"
    w = torch.zeros(2048, dtype=torch.bfloat16)
    t = torch.tensor([1], dtype=torch.float64)
    save_file({"up": w, "threshold": t, "gate": w.clone()}, str(f))
    with pytest.raises(ValueError, match="two tensors"):
        s.restore(f, s.sha(f))
    save_file({"up": w.float(), "threshold": t}, str(f))
    with pytest.raises(ValueError, match="invalid"):
        s.restore(f, s.sha(f))
