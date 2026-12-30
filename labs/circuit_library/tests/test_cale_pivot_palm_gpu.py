"""Test weight geometry, output partition, screening and factorial indexing."""

import math

import pytest

torch = pytest.importorskip("torch")
study = pytest.importorskip("experiments.cale.pivot_palm_gpu")
weights = study.weights


def test_edits_remove_only_the_reader_component_and_restore_uneven_chunks():
    W = torch.arange(1, 61, dtype=torch.bfloat16).view(5, 4, 3)
    saved = W.clone()
    u = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    ops, gram = weights.project(W, u, 2)
    assert W.equal(saved) and len(gram) == 5
    for i, row in enumerate(gram):
        n = float(W[i, 0].double().square().sum())
        assert row == [n, 0, 0, 0, n, -n, 0, -n, n, n, 0]
    assert not ops["cut"][:, 0].any()
    assert ops["cut"][:, 1:].equal(W[:, 1:])
    assert (ops["plus"][:, 1] + W[:, 0]).equal(W[:, 1])
    assert (ops["minus"][:, 1] - W[:, 0]).equal(W[:, 1])


def test_mixed_edits_are_complements_and_screen_is_signed():
    orig = torch.tensor([[[2.0, 5.0], [3.0, 7.0]], [[4.0, 8.0], [6.0, 2.0]]])
    mask = torch.tensor([[[True], [False]], [[False], [True]]])
    edits = weights.variants(orig, -orig, mask)
    assert edits["eight"].equal(-edits["others"])
    assert edits["eight"][0, 1].equal(orig[0, 1])
    ref = {
        "ids": torch.tensor([[7, 9], [9, 7]]),
        "weight": torch.tensor([[0.25, 0.75], [0.5, 0.5]]),
    }
    x = weights.score(
        orig, ref, torch.tensor([1.0, 0.0], dtype=torch.float64), torch.tensor([32, 34])
    )
    assert x.nonzero().flatten().tolist() == [7, 9] and x[7] == 2.5 and x[9] == -0.25


def test_five_bits_are_crossed_independently():
    routes = [torch.tensor([[float(j)]]) for j in range(4)]
    refs = [
        {
            "shared": torch.tensor([[float(2 + j)]]),
            "gate": torch.tensor([[float(j)]]),
            "mlp_gain": torch.tensor([[float(4 + j)]]),
        }
        for j in (0, 1)
    ]
    for j, x in enumerate(refs):
        x["write"] = study.write(routes[j * 3], *x.values())
    actual = study.grid(refs, routes)
    assert len(actual) == 32
    for i, y in actual.items():
        assert y.item() == pytest.approx(
            ((i % 4) + (2 + int(bool(i & 4))) / (1 + math.exp(-int(bool(i & 8)))))
            * (4 + int(bool(i & 16)))
        )


def test_screen_binds_workers_and_cannot_be_reused(tmp_path, monkeypatch):
    monkeypatch.setattr(study.p, "spec", lambda: {"test": 1})
    for j in [0, 2]:
        study.full.dump(
            tmp_path / f"selection-{j}.json", [j, study.p.spec(), [0] * 255 + [3]]
        )
    assert study.freeze(tmp_path, 1, [0] * 256) == [255, 0, 1, 2, 3, 4, 5, 6]
    with pytest.raises(ValueError):
        study.freeze(tmp_path, 1, [0] * 256)
