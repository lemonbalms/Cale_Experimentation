"""Limit recurrent scratch memory without changing the paired forward batch."""

from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import torch

from experiments.cale.causal_stats import check


def grouped(fn, query, key, value, g, beta, **kwargs):
    if len(query) <= 80:
        return fn(query, key, value, g=g, beta=beta, **kwargs)
    check(
        kwargs.get("initial_state") is None
        and not kwargs.get("output_final_state")
        and kwargs.get("cu_seqlens") is None,
        "requires independent no-cache rows",
    )
    tensors = (query, key, value, g, beta)
    check(all(len(t) == len(query) for t in tensors), "invalid recurrent batch")
    outputs = []
    for start in range(0, len(query), 80):
        q, k, v, decay, gate = (t[start : start + 80] for t in tensors)
        y, state = fn(q, k, v, g=decay, beta=gate, **kwargs)
        check(state is None, "unexpected recurrent state")
        outputs.append(y)
    return torch.cat(outputs), None


@contextmanager
def bounded():
    from transformers.models.qwen4_moe import modeling_qwen4_moe as model

    with patch.object(
        model,
        "torch_chunk_gated_delta_rule",
        partial(grouped, model.torch_chunk_gated_delta_rule),
    ):
        yield
