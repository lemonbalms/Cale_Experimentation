import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_clary_prefix as r


def test_checkpoint_rejects_reuse_and_changes_before_loading(tmp_path):
    x = torch.zeros(3)
    seal = r.store(tmp_path, 0, 1, x)
    with pytest.raises(ValueError, match="fresh"):
        r.store(tmp_path, 0, 1, x)
    with pytest.raises(ValueError, match="shape"):
        r.restore(tmp_path, 0, 1, seal)
    with pytest.raises(ValueError, match="hash"):
        r.restore(tmp_path, 0, 1, "0" * 64)
