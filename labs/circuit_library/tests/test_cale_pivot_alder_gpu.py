"""Verify the mixed residual, the BF16 restore and the compressed vocabulary."""

import pytest


def test_mixed_branches_and_channel_clamp():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_alder_gpu as gpu

    def state(a):
        return {
            "res": torch.full((3, 8), a),
            "shared": torch.full((3, 2), 2 * a),
            "gate": torch.zeros((3, 1)),
            "routed": torch.full((3, 2), 3 * a),
            "gain": torch.full((3, 4), 4 * a),
        }

    x, y = state(1.0), state(2.0)
    for mask, out in enumerate(gpu.tails(x, y)):
        res, s, e = (1 + int(bool(mask & bit)) for bit in (1, 2, 4))
        assert (out == res + (s + 3 * e) * 4 * e).all()
    # A paired product intervention should not also transfer an intrinsic gate.
    y["gate"].fill_(1)
    assert gpu.tails(x, y)[2].gt(gpu.tails(x, state(2.0))[2]).all()


def test_compressed_ranks_ties_and_undo():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_alder_gpu as gpu

    head = torch.nn.Linear(4, 60, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        head.weight.fill_(-1)
        head.weight[32].fill_(1)
        head.weight[35].fill_(2)
        head.weight[34].copy_(torch.tensor([0, 1, 2, 3]))
        head.weight[51, 0] = 3
        original = head.weight.clone()
        edits = {
            k: (torch.full_like(original[34], v), original[34].float() - v)
            for k, v in zip(gpu.p.EDITS, (4, -1, 2), strict=True)
        }
        out = gpu.score(
            head, torch.eye(4, dtype=torch.bfloat16), torch.full((4,), 51), edits
        )
        assert out[0] == [1, -1, 0, 2, 3, 51, 35, 3, 2, 4, -1, 2]
        assert out[2][5:9] == [35, 32, 2, 1]
        assert original.equal(head.weight)
        wrong = gpu.top_without_c(torch.zeros(2, 60))
        with pytest.raises(ValueError, match="exact top ranks"):
            gpu.check_ranks(torch.ones(2, 60), wrong)
