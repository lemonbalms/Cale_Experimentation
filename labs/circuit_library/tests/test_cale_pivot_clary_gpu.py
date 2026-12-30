import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_clary_gpu as gpu
from experiments.cale import pivot_clary_routes as r


def test_every_mask_changes_only_declared_writes_in_native_order():
    for mask in gpu.p.VERTICES:
        assert gpu.join([0] * 4, [8, 4, 2, 1], mask) == int(mask, 2)
    a = [torch.tensor(x, dtype=torch.bfloat16) for x in (512, 1, -512, 1)]
    assert gpu.join(a, a, "1111").item() == 1


def test_same_set_keeps_live_order_while_changed_sets_are_reweighted():
    logits = torch.tensor([[1.0, 2.0, 3.0], [1.0, 3.0, 2.0]])

    def state(ids):
        k = torch.tensor(ids)
        return {"ids": k, "logits": logits, "weight": r.restricted(logits, k, True)}

    a = state([[0, 1], [0, 1]])
    b = state([[1, 0], [2, 1]])
    ids, weight, swap, order = r.holds(a, b, True)
    assert swap == [0, 1] and order == [1, 0]
    assert ids.tolist() == [[1, 0], [0, 1]] and weight[0].equal(b["weight"][0])
    assert torch.allclose(weight[1], torch.tensor([1.0, 3.0]).softmax(-1))
    assert r.restricted(logits, ids, False)[1].sum() < 1
    a["weight"][0, 0] += 1
    with pytest.raises(ValueError, match="router weights"):
        r.holds(a, b, True)


def test_full_vocabulary_exclusion_handles_repeated_ends_and_ties():
    tokens = torch.tensor([[33, 34, 35, 36, 37, 33], [35, 36, 37, 38, 39, 34]])
    logits = torch.zeros(2, 100)
    logits[0, 33] = 4
    logits[0, 40] = 2
    logits[0, 34] = 3
    logits[1, 34] = logits[1, 90] = 5
    y = gpu.pack(logits, tokens, 0, torch.tensor([40, 34]))
    assert y[0][:9] == [4, 2, 4, 3, 0, 0, 0, 2, 40]
    assert y[1][7:9] == [5, 90] and y[1][11:] == [5, 5]
    assert logits[0, 33] == 4
