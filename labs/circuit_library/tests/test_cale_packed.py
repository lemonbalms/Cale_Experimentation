"""The packed artifact must retain original channel identities, even for empty experts."""

import json

import numpy as np
import pytest

from experiments.cale import pack_model, preflight


def sample():
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(8)
    gate = torch.randn(3, 16, 16, generator=rng, dtype=torch.bfloat16)
    down = torch.randn(3, 16, 8, generator=rng, dtype=torch.bfloat16)
    keep = np.zeros((3, 8), dtype=bool)
    keep[0] = True
    keep[2, [1, 4, 7]] = True
    return gate, down, keep


def test_packed_weights_preserve_gate_up_and_down_channels_exactly():
    gate, down, keep = sample()
    import torch

    from experiments.cale.packed_runtime import PackedExperts

    data = pack_model.pack_experts(gate, down, keep)
    pack_model.check_packed(data, keep, gate, down)
    new = PackedExperts(data, keep.shape)
    assert new.offsets.tolist() == [0, 8, 8, 11]
    assert new.lookup[1].tolist() == [-1] * 8
    g = new.expand(None)
    d = new.expand(None, True)
    assert (g == gate * torch.from_numpy(np.tile(keep, (1, 2)))[:, :, None]).all()
    assert (d == down * torch.from_numpy(keep[:, None, :])).all()
    assert sum(t.nbytes for t in data.values()) == 11 * (3 * 16 * 2 + 4)


def test_cpu_packed_reader_respects_routes_and_expert_weights():
    gate, down, keep = sample()
    import torch

    from experiments.cale.packed_runtime import PackedExperts

    x = torch.arange(48).reshape(3, 16).bfloat16() / 64
    routes = torch.tensor([[0, 1], [2, 1], [2, 0]])
    weights = torch.tensor([[0.25, 0.75], [0.50, 0.50], [0.75, 0.25]])
    small = PackedExperts(pack_model.pack_experts(gate, down, keep), keep.shape)
    y = small(x, routes, weights)
    expanded = x.repeat_interleave(2, 0)
    g, u = (
        torch.bmm(gate[routes.flatten()], expanded.unsqueeze(-1))
        .squeeze(-1)
        .chunk(2, -1)
    )
    z = torch.nn.functional.silu(g) * u * torch.from_numpy(keep)[routes.flatten()]
    out = torch.bmm(down[routes.flatten()], z.unsqueeze(-1)).squeeze(-1)
    expected = (out.view(3, 2, -1) * weights.unsqueeze(-1)).sum(1).to(x.dtype)
    assert torch.equal(y, expected)


def test_invalid_indices_and_modified_weights_are_rejected():
    a, b, keep = sample()
    from experiments.cale.packed_runtime import PackedExperts

    data = pack_model.pack_experts(a, b, keep)
    data["up"][0, 0] += 2
    with pytest.raises(ValueError, match="lossy"):
        pack_model.check_packed(data, keep, a, b)
    data["index"][0] = data["index"][1]
    with pytest.raises(ValueError, match="channel indices"):
        PackedExperts(data, keep.shape)
    with pytest.raises(ValueError, match="changed"):
        pack_model.check_packed(data, keep)
    with pytest.raises(ValueError, match="shape"):
        pack_model.pack_experts(a, b[:1], keep)


def test_numeric_ngram_shard_order_and_missing_part():
    mapping = {pack_model.GRAM + f"shard_{i}.weight": i for i in range(127, -1, -1)}
    assert [mapping[k] for k in pack_model.lookup_parts(mapping)] == list(range(128))
    mapping.popitem()
    with pytest.raises(ValueError, match="table"):
        pack_model.lookup_parts(mapping)


def test_verification_rejects_modified_checkpoint_shard(tmp_path):
    file = tmp_path / "fixture.safetensors"
    file.write_bytes(b"input")
    (tmp_path / "packed.json").write_text(
        json.dumps(
            {
                "revision": preflight.REVISION,
                "format": pack_model.FORMAT,
                "files": {file.name: pack_model.digest(file)},
            }
        )
    )
    pack_model.verify(tmp_path)
    file.write_bytes(b"other")
    with pytest.raises(ValueError, match="integrity"):
        pack_model.verify(tmp_path)


def test_packed_audit_separates_matching_scores_from_matching_responses(tmp_path):
    from experiments.cale import full, packed_audit

    questions = [
        {
            "id": g,
            "split": g,
            "gold": gold,
            "prompt": prompt,
            "options": [gold, "a", "b", "c"],
        }
        for g, gold, prompt in (
            ("math", "3", "What is 2+1?"),
            ("capital", "Paris", "What is the capital of France?"),
        )
    ]
    for name in ("before", "after"):
        folder = tmp_path / name
        folder.mkdir()
        for i, q in enumerate(questions):
            answer = q["gold"]
            if not i and name == "after":
                answer = "**3**"
            full.dump(
                folder / f"free-{i}.json",
                [{"id": q["id"], "status": "ok", "answer": answer, "tokens": 5}],
            )
        full.dump(
            folder / "choice.json",
            [
                {
                    "id": q["id"],
                    "rotation": r,
                    "logits": [0, 0, 0, 1] if r else [1, 0, 0, 0],
                }
                for q in questions
                for r in (0, 1)
            ],
        )
    stats = packed_audit.compare(tmp_path / "before", tmp_path / "after", questions)
    assert stats["same_final_text"] == 1
    assert stats["identical_choice_vectors"] == 4
    assert stats["changes"]["content"] == {"gains": [], "losses": []}
    assert stats["changes"]["strict"]["losses"] == ["math"]
