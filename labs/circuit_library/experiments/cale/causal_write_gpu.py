"""Separate causal-convolution spillover from prefix state at the scan input."""

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.cale import causal_gate_gpu as runner
from experiments.cale import causal_write as p
from experiments.cale.causal_stats import check


def exchange(z, mask, sets, site):
    n, t = mask.shape
    check(z.shape[:2] == (len(p.ARMS) * n, t), "unexpected scan dimensions")
    x = z.reshape(len(p.ARMS), n, t, -1)
    data = dict(zip(p.ARMS, x.unbind(), strict=True))
    result = []
    prefix = (~mask)[..., None]
    if site == "out":
        use = torch.zeros(32, dtype=torch.bool, device=z.device)
        use[sets["set"]] = True
        readout = mask[..., None] & use.repeat_interleave(128)
    for name, v in data.items():
        if "-" in name:
            verb, part = name.split("-")
            source = data["question" if verb == "hold" else "base"]
            donor = data["base" if verb == "hold" else "question"]
            if site == "in":
                if part in ("prefix", "spill"):
                    v = torch.where(prefix, donor, source)
            elif site == "out":
                v = torch.where(readout, v, source)
                if part == "q":
                    check(torch.equal(v, source), "prefix query changed receiver")
                if part == "kvgb":
                    alt = data[verb + "-qkvgb"]
                    check(
                        torch.equal(v, torch.where(readout, alt, source)), "query leak"
                    )
            elif part == "prefix":
                check(
                    torch.equal(v, torch.where(prefix, donor, v)),
                    "failed prefix replay",
                )
            elif part == "spill":
                check(torch.equal(v, data[verb + "-prefix"]), "different spill donor")
                v = torch.where(prefix, source, v)
            elif site in part:
                v = torch.where(prefix, donor, source)
        result.append(v)
    return torch.stack(result).reshape_as(z)


@contextmanager
def intervention(attn, mask, sets, *, exchange=exchange, operator=None):
    owner = sys.modules[type(attn).__module__]
    scan = owner.torch_chunk_gated_delta_rule
    called = []

    def step(q, k, v, *, g, beta, **kw):
        check(kw.get("initial_state") is None, "expected full prefill")
        called.append("scan")

        def swap(x, site):
            return exchange(x, mask, sets, site)

        compute = (
            scan
            if operator is None
            else lambda *a, **opts: operator(scan, mask, *a, **opts)
        )
        return compute(
            swap(q, "q"),
            swap(k, "k"),
            swap(v, "v"),
            g=swap(g, "g"),
            beta=swap(beta, "b"),
            **kw,
        )

    def change(site):
        def hook(module, args):
            called.append(site)
            return (exchange(args[0], mask, sets, site), *args[1:])

        return hook

    h = attn.register_forward_pre_hook(change("in"))
    last = attn.out_proj.register_forward_pre_hook(change("out"))
    try:
        with patch.object(owner, "torch_chunk_gated_delta_rule", step):
            yield
    finally:
        h.remove()
        last.remove()
    check(called == ["in", "scan", "out"], "wrong scan call sequence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("out", "packed", "source"):
        parser.add_argument(k, type=Path)
    parser.add_argument("shard", choices=p.weight.order.SHARDS)
    runner.run(**vars(parser.parse_args()), experiment=p, intervention=intervention)
