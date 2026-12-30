import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_caper_gpu as gpu


def test_carry_mlp_and_attention_have_independent_switches():
    edges = [[torch.tensor(0)] * 3, [torch.tensor(v) for v in (4, 2, 1)]]
    assert [gpu.join(edges, f"{i:03b}").item() for i in range(8)] == list(range(8))


def test_rounded_carry_and_mlp_are_added_before_attention():
    row = [torch.tensor(v, dtype=torch.bfloat16) for v in (512, 1, -512)]
    assert gpu.join([row, row], "101") == 0
    assert row[0] + row[2] + row[1] != 0
