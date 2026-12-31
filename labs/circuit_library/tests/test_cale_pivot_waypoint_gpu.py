"""Deliberately corrupt the runner and route alignments."""

import numpy as np
import pytest

from experiments.cale import pivot_waypoint as p
from experiments.cale import pivot_waypoint_verify as verify


def test_rejects_identical_ids_scored_differently_and_unranked_winners():
    y = np.tile([2, 0, 33, 35, 2, 1, 1, -2], (29, 64, 1)).astype("float32")
    ids = np.tile([33, 34, 35, 36], (64, 1))
    verify.scores(y, ids)
    for col, val in ((0, 1), (1, 1.5), (2, 35), (4, -1), (6, 2), (7, np.nan)):
        z = y.copy()
        z[7, 11, col] = val
        with pytest.raises(ValueError):
            verify.scores(z, ids)
    ids[:, 3] = 34
    with pytest.raises(ValueError, match="same candidate"):
        verify.scores(y, ids)


def test_controls_are_anchored_on_the_correct_side():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_waypoint_gpu as g

    tapes = [
        {
            k: torch.arange(29)[:, None, None, None].expand(29, 1, 64, 1) + 100 * j
            for k in "qkv"
        }
        for j in range(4)
    ]
    for label in p.ARMS:
        peer = g.reciprocal(label)
        assert g.reciprocal(peer) == label
        for j in range(4):
            a, b = g.treatment(tapes, j, label)
            c, d = g.treatment(tapes, j ^ 2, peer)
            assert all(torch.equal(a[k], c[k]) and torch.equal(b[k], d[k]) for k in a)
            if label in ("home", "away"):
                continue
            layer, site, side, route = label.split(".")
            anchor = j if side == "put" else j ^ 2
            ix = p.PATCHES.index((int(layer), site)) + 1
            for k in a:
                for pos in (18, 58, 59, 61, 63):
                    change = route == "open" or (route == "only") == (
                        k in "kv" and pos in (58, 61)
                    )
                    expected = ix if change else 0
                    assert int(a[k][0, pos, 0]) == 100 * anchor + expected
                    assert int(b[k][0, pos, 0]) == 100 * (anchor ^ 1) + expected


def test_35_boundary_requires_exact_tokenwise_replay():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_waypoint_gpu as g

    tape = {k: torch.zeros((29, 1, 64, 1), dtype=torch.bfloat16) for k in "qkv"}
    peer = {k: torch.ones_like(v) for k, v in tape.items()}
    for s, positions in p.SITES.items():
        for k in "kv":
            tape[k][g.INDEX[35, s], 0, positions, 0] = 1
    snap = {k: tape[k][0] for k in "qkv"}
    g.check_tape(tape, peer, snap)
    tape["q"][-1] += 1
    with pytest.raises(ValueError, match="pointwise"):
        g.check_tape(tape, peer, snap)


def test_live_suffix_hook_leaves_no_state_on_yield(monkeypatch):
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_waypoint_gpu as g

    monkeypatch.setattr(torch.Tensor, "cuda", lambda v: v)
    layer = torch.nn.Module()
    layer.mlp_hyper_connection = torch.nn.Identity()
    monkeypatch.setattr(
        g.st, "forward", lambda layer, b, x: layer.mlp_hyper_connection(x)
    )
    x = torch.ones(2, 64, 3)
    last = torch.randn(95, 2, 3)
    out = []
    for row in g.before_suffix(layer, {"b": (None, None), "last": last}, x, x):
        assert layer.mlp_hyper_connection(x).equal(x)
        out.append(row)
    assert torch.cat(out).equal(last)
    assert not layer.mlp_hyper_connection._forward_pre_hooks
