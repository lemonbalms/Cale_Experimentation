"""Replay a routing decision at the original token shape and summation precision."""

import torch

from experiments.cale import pivot_tally_gpu as tally
from experiments.cale.causal_stats import check


def last(x):
    return x.reshape(64, 64, -1)[:, -1].contiguous()


def restricted(logits, ids, normalize):
    prob = logits.softmax(-1, dtype=torch.float).gather(1, ids)
    if normalize:
        prob = prob / prob.sum(-1, keepdim=True)
    return prob.to(logits.dtype)


def holds(a, b, normalize):
    for r in (a, b):
        check(
            restricted(r["logits"], r["ids"], normalize).equal(r["weight"]),
            "native router weights",
        )
    same = (a["ids"].sort(1).values == b["ids"].sort(1).values).all(1)
    exact = (a["ids"] == b["ids"]).all(1)
    # Keep the last operation bit-identical if only the order differs.
    ids = torch.where(same[:, None], b["ids"], a["ids"])
    weight = restricted(b["logits"], ids, normalize)
    check(weight[same].equal(b["weight"][same]), "set preservation")
    return ids, weight, (~same).int().tolist(), (same & ~exact).int().tolist()


def replay(layer, a, b):
    ids, weights, swap, order = holds(a, b, layer.mlp.gate.norm_topk_prob)
    grid = layer.mlp.experts
    ex = getattr(grid, "grid", grid).ex

    def read(x, k, w):
        return tally.fixed(ex, x.contiguous(), k.contiguous(), w.contiguous())

    for r in (a, b):
        check(
            read(r["x"], r["ids"], r["weight"]).equal(r["routed"]),
            "native routed replay",
        )
    fixed = read(b["x"], ids, weights)
    same = torch.tensor(swap, device=ids.device) == 0
    check(fixed[same].equal(b["routed"][same]), "unchanged expert set")
    return [fixed, read(b["x"], a["ids"], a["weight"]), a["routed"]], {
        "swap": swap,
        "order": order,
    }
