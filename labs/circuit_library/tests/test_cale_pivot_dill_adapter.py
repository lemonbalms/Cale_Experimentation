import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file

from experiments.cale import pivot_dill_adapter as d


@torch.inference_mode()
def test_hook_modifies_only_chosen_input_and_removes_cleanly(tmp_path):
    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = torch.nn.Linear(64, 512, bias=False).bfloat16()
            self.up_proj = torch.nn.Linear(64, 512, bias=False).bfloat16()

        def forward(self, x):
            return x

    torch.manual_seed(577)
    expert = Probe()
    x = torch.randn(6, 64).bfloat16()
    original = x.clone()
    path = tmp_path / "test.safetensors"
    save_file({"DB": torch.eye(4, dtype=torch.float64)[:2].clone()}, str(path))
    with pytest.raises(ValueError, match="digest"):
        d.Adapter(expert, path, "wrong")
    apply = d.Adapter(expert, path, d.digest(path))
    for c in "DB":
        with apply.attach(c, [1, 5]):
            y = expert(x)
        assert (
            expert(x).equal(original)
            and not y.equal(x)
            and y[[0, 2, 3, 4]].equal(original[[0, 2, 3, 4]])
        )
        assert y[[1, 5]].equal(apply.apply(x[[1, 5]], c))
