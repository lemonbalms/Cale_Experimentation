"""Check weight changes, inverse edits and cleanup without a checkpoint."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from experiments.cale import lexical_cpu as cpu
from experiments.cale import lexical_lookup as lookup


def test_sparse_weight_edits_are_static_and_restore_even_on_error():
    table = torch.nn.Embedding(8, 2048, dtype=torch.bfloat16)
    with torch.no_grad():
        table.weight.copy_(torch.arange(8, dtype=torch.bfloat16)[:, None])
    old = table.weight.detach().clone()
    ids = torch.tensor([[3, 2, 5, 7], [2, 3, 7, 5]])
    lm = SimpleNamespace(embed_tokens=table)
    keys = [2, 3]
    native = old[keys]
    controls, record = cpu.variants(native, "token", {2: 3, 3: 2})
    assert record["count"] == 2
    edits = {"token": (keys, native, controls)}
    for name in ("joint", "token", "ngram", "undo"):
        with lookup.install(lm, edits, "token", name):
            actual = lm.embed_tokens(ids)
        changed = name in ("joint", "token")
        assert torch.equal(
            actual, table(ids[:, [1, 0, 2, 3]]) if changed else table(ids)
        )
        assert lm.embed_tokens is table and torch.equal(old, table.weight)
    with (
        pytest.raises(ValueError, match="lookup count"),
        lookup.install(lm, edits, "token", "joint"),
    ):
        lm.embed_tokens(ids[:, 1:])
    assert lm.embed_tokens is table and torch.equal(old, table.weight)
    with (
        pytest.raises(ValueError, match="unused"),
        lookup.install(lm, edits, "token", "undo"),
    ):
        pass
    assert lm.embed_tokens is table


def test_gram_indices_require_explicit_no_cache_and_do_not_retain_hooks():
    class Gram(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_multipliers = torch.tensor([1])
            self.ngram_embedding = torch.nn.Embedding(12, 8)

        def forward(self, ids, cache):
            assert cache is None
            return self.ngram_embedding(ids + 1)

    gram = Gram()
    lm = SimpleNamespace(
        layers=[None, SimpleNamespace(ple=SimpleNamespace(ple_embedding=gram))]
    )
    assert cpu.addresses(lm, [[3, 4]]).tolist() == [[4, 5]]
    assert gram(torch.tensor([[3, 4]]), None).shape == (1, 2, 8)
