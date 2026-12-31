"""Independent counterexamples to rank, readout and position checks."""

import numpy as np
import pytest

from experiments.cale import pivot_neighbor as p
from experiments.cale import pivot_neighbor_verify as verify


def test_exploratory_rival_is_fixed_across_wins_errors_and_both_wordings():
    y = np.tile([4, 3, 2, 11, 12, 4, 3, 0, 1], (len(p.PATHS), 64, 1))
    ids = np.tile([11, 12, 13], (64, 1))
    a = {"scores": y, "ids": ids}
    b = {"scores": np.tile([2, 3, 4, 13, 12, 4, 3, 2, 1], (1, 64, 1)), "ids": ids}
    rival = verify.rivals(a, b)
    assert rival.tolist() == [[12, 13]] * 64
    extra = np.column_stack((np.tile([11, 12, 13, 14, 15, 16], (64, 1)), rival))
    record = {
        "extraIds": extra,
        "competitors": np.tile([4, 3, 2, 1, 0, -1, 3, 2], (len(p.PATHS), 64, 1)),
    }
    verify.check_extra(record, y, extra, ids)
    record["competitors"][1, 3, 6] -= 1
    with pytest.raises(ValueError):
        verify.check_extra(record, y, extra, ids)


def test_first_second_tied_and_hidden_ranks():
    ids = np.tile([11, 12, 13], (64, 1))
    valid = np.repeat(
        np.array(
            [
                [4, 3, 2, 11, 12, 4, 3, 0, 1],
                [3, 3, 2, 11, 12, 3, 3, 0, 2],
                [3, 4, 3, 12, 13, 4, 3, 1, 2],
                [1, 3, 2, 14, 12, 4, 3, 3, 1],
            ]
        )[:, None, :],
        64,
        axis=1,
    )
    verify.scores(valid, ids, range(4))
    for arm, col, val in (
        (0, 3, 12),
        (1, 8, 1),
        (2, 7, 0),
        (3, 7, 1),
        (1, 5, 4),
        (0, 2, 7),
        (0, 4, 11),
    ):
        altered = valid.copy()
        altered[arm, 51, col] = val
        with pytest.raises(ValueError):
            verify.scores(altered, ids, range(4))


def test_alias_invariants_reject_mixed_sources():
    y = np.zeros((len(p.PATHS), 64, 9))
    verify.audit_routes(y)
    for key in ("last34.only", "read34.closed", "read35.only", "final.all.closed"):
        v = y.copy()
        v[p.PATHS.index(key), 0, 1] = 1
        with pytest.raises(ValueError):
            verify.audit_routes(v)


def test_all_and_final_only_head_subsets_are_disjoint_and_involutive():
    torch = pytest.importorskip("torch")
    from experiments.cale.pivot_neighbor_gpu import replace

    torch.set_num_threads(1)
    a = torch.zeros(2, 64, 4096)
    b = torch.arange(a.numel()).view_as(a).float() + 1
    for k, sub in p.GROUPS.items():
        for token in ("heads", "final"):
            key = token + "." + k
            x = replace(a, b, key)
            expected = torch.zeros_like(a)
            for h in sub:
                expected[
                    :, 63 if token == "final" else 0 :, h * 256 : (h + 1) * 256
                ] = b[:, 63 if token == "final" else 0 :, h * 256 : (h + 1) * 256]
            assert torch.equal(x, expected)
            assert torch.equal(replace(x, a, key), a)
            assert torch.equal(x + replace(b, a, key), b)
            assert torch.equal(
                replace(a.flatten(0, 1), b.flatten(0, 1), key).view_as(a), x
            )


def test_measured_layer_hooks_are_reversible(monkeypatch):
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_neighbor_gpu as g

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.o_proj = torch.nn.Identity()

        def forward(self, x):
            return self.o_proj(x * 2), None

    class Layer(torch.nn.Module):
        layer_type = "indexed_attention"

        def __init__(self):
            super().__init__()
            self.self_attn = Attention()

    layer = Layer()
    monkeypatch.setattr(g.st, "forward", lambda layer, b, x: x + layer.self_attn(x)[0])
    a = torch.zeros((1, 64, 4096))
    b = torch.ones_like(a)
    src, tar = {}, {}
    g.forward(layer, {}, a, 35, watch=src)
    g.forward(layer, {}, b, 35, watch=tar)
    only = g.forward(layer, {}, a, 35, edit=("heads.h7", src, tar))
    closed = g.forward(layer, {}, b, 35, edit=("heads.h7", tar, src))
    assert only.sum() == 2 * 64 * 256 and torch.equal(only + closed, 3 * b)
    for key in ("final.all", "read35"):
        x = g.forward(layer, {}, a, 35, edit=(key, src, tar))
        assert torch.equal(x[:, :63], a[:, :63]) and torch.equal(x[:, 63], 2 * b[:, 63])
    with pytest.raises(ValueError, match="reference operand"):
        g.forward(layer, {}, b, 35, edit=("heads.h7", src, tar))
    assert torch.equal(g.st.forward(layer, {}, a), a)
