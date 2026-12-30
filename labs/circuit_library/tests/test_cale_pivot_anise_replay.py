from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_anise_replay as r


@torch.no_grad()
def test_prior_rows_in_exact_coordinate_order_and_checksum(tmp_path):
    torch.manual_seed(575)
    layer = torch.nn.Linear
    h = SimpleNamespace(
        gate_proj=layer(32, 512, bias=False),
        up_proj=layer(32, 512, bias=False),
        down_proj=layer(512, 32, bias=False),
    )
    sha, _ = r.r.archive(h, tmp_path, 2)
    path = tmp_path / "path-2.safetensors"
    bases, restore = r.recovered(h, path, sha)
    assert len(bases) == 3
    for (w, _, _), pair in zip(bases, r.p.GROUPS, strict=True):
        expected = torch.stack(
            [a.weight[j] for j in pair for a in (h.gate_proj, h.up_proj)]
        )
        assert w.equal(expected.double())
    orig = {k: v.clone() for k, v in r.r.matrices(h).items()}
    for v in r.r.matrices(h).values():
        v[[223, 140]] = 0
    restore()
    assert all(orig[k].equal(v) for k, v in r.r.matrices(h).items())
    with path.open("ab") as out:
        out.write(b"!")
    with pytest.raises(
        (AssertionError, ValueError, RuntimeError), match="read-only archive"
    ):
        restore()
