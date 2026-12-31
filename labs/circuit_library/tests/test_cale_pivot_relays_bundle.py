"""Validate the local mean independently of the paired intervention runner."""

import pytest

from experiments.cale import pivot_relays_bundle as b


def test_reject_invalid_size_and_contents(tmp_path):
    f = tmp_path / b.NAME
    for size in (0, 131072):
        f.write_bytes(bytes(size))
        with pytest.raises(ValueError, match="unexpected"):
            b.Intervention(f)


def test_exact_standalone_transform_without_donor_input(tmp_path):
    from pathlib import Path

    root = Path(b.__file__).parent
    if not (root / "pivot-745" / b.NAME).is_file():
        pytest.skip("local direction")
    import numpy as np

    path = root / "pivot-745" / b.NAME
    raw = path.read_bytes()
    f = tmp_path / b.NAME
    f.write_bytes(raw)
    tool = b.Intervention(f)
    f.unlink()
    for j in range(3):
        ref = np.load(root / f"pivot-745/directions-{j}.npy", allow_pickle=False)
        assert np.array_equal(b.decode(raw), ref[1])
    bad = bytearray(raw)
    bad[-1] ^= 1
    with pytest.raises(ValueError):
        b.decode(bad)
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_relays_gpu as g

    torch.manual_seed(748)
    # The test checks BF16 numerical identity, not accuracy on a second task.
    x, y = torch.randn(2, 4, 64, 8192).bfloat16()
    original = x.clone()
    d = torch.from_numpy(ref[1])
    for direction, sign in [("toCapital", 1), ("toUppercase", -1)]:
        edit = tool.apply(x, layer=34, direction=direction)
        for other in (y, x):
            z, _ = g.modes(x, other, sign * d)
            assert torch.equal(edit[:, [59, 60]], z["mean"])
        assert edit[:, :59].equal(x[:, :59]) and edit[:, 61:].equal(x[:, 61:])
        assert x.equal(original)
    with pytest.raises(ValueError):
        tool.apply(x, layer=35, direction="toCapital")
    with pytest.raises(ValueError):
        tool.apply(x[:, :63], layer=34, direction="toCapital")
    with pytest.raises(ValueError):
        tool.apply(x, layer=34, direction="typo")
