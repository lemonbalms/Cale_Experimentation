"""Guard the contents of the injected key controls and the local geometry."""

import pytest


def test_only_controlled_keys_differ_with_identical_values():
    torch = pytest.importorskip("torch")
    from experiments.cale.keypath_paths import controls

    raw = {"k": torch.zeros((1, 30)), "v": torch.full((1, 30), 4.0)}
    true = {"k": torch.eye(30)[:1], "v": torch.full((1, 30), 7.0)}
    wrong = {"k": torch.eye(30)[2:3] * 9, "v": torch.full((1, 30), 11.0)}
    variants, stats = controls(raw, true, wrong)
    assert set(variants) == set("ACW")
    assert stats == {"length": 1.0, "ratio": [1.0] * 3, "cos": [0.0] * 3}
    for c, j in zip("ACW", [10, 6, 2], strict=True):
        value, mask = variants[c]
        assert mask == "b" and torch.equal(value["v"], true["v"])
        assert torch.equal(value["k"], torch.eye(30)[j : j + 1])


def test_interaction_ignores_source_position_and_unchanged_prefix():
    torch = pytest.importorskip("torch")
    from experiments.cale.keypath_paths import geometry

    table = {k: torch.zeros(1, 94, 2) for k in "0kvb"}
    table["b"][:, :56] = 500
    table["v"][0, 56, 0] = 1
    table["b"][0, 56, 0] = 3
    table["b"][0, 93, 1] = 4
    table["k"][0, 93, 1] = 4
    assert geometry(table) == pytest.approx(
        {"v0": 1, "v1": 3, "k0": 4, "k1": 20**0.5, "interaction": 2, "v_cos": 1}
    )
    table["v"].zero_()
    assert geometry(table)["v_cos"] is None
