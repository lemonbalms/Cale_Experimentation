"""Check the serial residual and the head slice separately from the model."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_rooibos_producers as r


def row(k):
    def full(v, n=8):
        return torch.full((2, n), float(v))

    return {
        "operands": {
            "input": full(k),
            "attention": full(k * 2),
            "routed": full(k * 3, 2),
            "shared": full(k * 4, 2),
            "gain": full(1, 4),
        },
        "swaps": {"h22": full(8 * k)},
        "bridge": (full(k * 10), full(k * 20)),
        "changed": {"h22": {"remove": full(10 * k)}},
        "edited_head": {"remove": full(30 * k)},
    }


def test_source_and_complement_share_recipient_bridge_until_carry_drop():
    x, y = row(1), row(10)
    for mask, want in {
        0: 40,
        1: 49,
        30: 121,
        31: 130,
        60: 310,
        33: 46,
        43: 190,
    }.items():
        assert (r.parts(x, y, mask) == want).all()
    a, b = r.edited(x, y, "h22", "remove", True)
    assert (a == 48).all() and (b == 68).all()
    assert (r.edited(x, y, "h22", "remove", False)[1] == 210).all()


def test_only_one_head_moves_and_neither_input_changes():
    a = torch.zeros(3, 4096)
    for j in (21, 22, 23):
        b = torch.ones_like(a)
        c = r.exchange(a, b, j)
        assert c.sum() == 3 * 128 and c[:, 128 * j : 128 * (j + 1)].min() == 1
        assert r.exchange(c, a, j).equal(a) and not a.any() and b.min() == 1


def test_head_edits_touch_real_columns_and_restore_on_exception():
    g = torch.Generator().manual_seed(621)
    w = torch.randn(2048, 4096, generator=g, dtype=torch.bfloat16)
    v = torch.randn(8192, generator=g, dtype=torch.float64)
    saved = w.clone()

    def read(tag):
        changed = (w != saved).any(0).nonzero().flatten()
        if tag in ("before", "after"):
            assert not len(changed)
        else:
            assert changed.tolist() == list(range(22 * 128, 23 * 128))
            if tag == "minus":
                raise ValueError("abort")

    with pytest.raises(ValueError, match="abort"):
        r.edit_head(w, v, read)
    assert w.equal(saved)
