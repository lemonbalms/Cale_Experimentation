"""CPU PyTorch identities also run on the CUDA worker host before replay."""

import pytest


def test_signed_scores_recover_known_columns_and_restore_bf16():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_quill_edit_gpu as g

    w = t.eye(512, dtype=t.bfloat16)
    x = w[:4].clone()
    y = w[100:104].clone()
    a, b = g.fit(x, x, w), g.fit(y, y, w)
    assert a["ids"][:4] == list(range(4))
    assert b["ids"][:4] == list(range(100, 104))
    assert sum(a["summary"]["scores"]) == pytest.approx(3.0)
    assert a["summary"]["rounding"] == 0
    with pytest.raises(ValueError, match="calibration rank"):
        g.fit(x, t.zeros_like(x), w)
    edits, meta = g.weight_bank(w, a, b)
    assert t.equal(w, t.eye(512, dtype=t.bfloat16))
    assert t.equal(edits["restore"], w)
    assert t.equal(edits["only"] + edits["union"], w)
    assert meta["frobenius"]["matrix"] == pytest.approx(
        meta["frobenius"]["other_matrix"]
    )
    for j, idx in enumerate(a["ids"]):
        assert t.equal(edits[f"rank{j}"][:, idx], t.zeros_like(x[0]))
        assert (w - edits[f"rank{j}"]).count_nonzero() == 1
    for k in (
        "matrix",
        "other_matrix",
        "columns",
        "matched",
        "union",
        "only",
        "zero",
        "restore",
    ):
        assert meta["matrices"][k] == g.digest(edits[k])
    assert t.equal(x @ edits["matrix"].T, g.activation(x, a, False))
    assert t.equal(g.activation(x, a, True), x.float().mean(0).to(x.dtype).expand_as(x))


def test_exchange_moves_selected_inputs_per_quartet_without_changing_other_rows():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_quill_edit_gpu as g

    x = t.arange(64 * 8).reshape(64, 8).float()
    w = t.eye(8)
    changed = g.exchange(x, [1, 4])
    for i in range(64):
        for j in range(8):
            src = i // 4 * 4 + (i + 1) % 4 if j in (1, 4) else i
            assert changed[i, j] == x[src, j]
    assert t.equal(g.project(x, w), x)
    assert t.equal(g.project(changed, w), changed)
    assert t.equal(g.project(x, w * 0), t.zeros_like(x))


def test_weight_and_output_ablation_agree_up_to_bf16_rounding():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_quill_edit_gpu as g

    rng = t.Generator().manual_seed(380)

    def draw(*dims):
        return t.randn(*dims, generator=rng).bfloat16()

    w = draw(96, 512)
    x = draw(64, 512)
    z = g.project(x, w)
    a, b = [g.fit(x[i : i + 4], z[i : i + 4], w) for i in [0, 4]]
    edits, _ = g.weight_bank(w, a, b)
    mat = g.project(x, edits["matrix"])
    act = g.activation(z, a, False)
    assert (mat.float() - act.float()).norm() < 0.01 * z.float().norm()
    assert not t.equal(mat, act)
    assert t.equal(g.project(x, edits["restore"]), z)
    assert t.equal(g.activation(z, a, True).flip(0), g.activation(z.flip(0), a, True))
