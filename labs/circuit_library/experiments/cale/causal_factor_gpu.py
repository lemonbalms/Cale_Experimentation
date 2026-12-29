"""Intervene only at layer 21 outputs, with hidden states aligned by physical slot."""

from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import torch

from experiments.cale import causal_factor as p
from experiments.cale import causal_gate_gpu as runner
from experiments.cale import causal_link_gpu as link
from experiments.cale import causal_notation_gpu as aligned
from experiments.cale import causal_place_gpu as place
from experiments.cale import lab_plan
from experiments.cale.causal_stats import check


def batches(rows, lm, tok, phase):
    with patch.object(lab_plan, "text", p.render):
        return place.batches(rows, lm, tok, phase, forms=p.FORMS)


def route(z, mask, masks, log):
    n, t = mask.shape
    check(n == 8 and z.shape == (n * len(p.ARMS), t, 4096), "unexpected shape")
    data = link.parts(z, n, t, p.ARMS)
    src = data["base"]
    check(all(torch.equal(v, src) for v in data.values()), "nonidentical upstream run")
    pair = masks["pair_last"]
    other = masks["other_last"]
    for m in (mask, pair, other):
        check((m == m[0]).all(), "unmatched slots")
    check(
        (pair.sum(1) == 2).all()
        and (other.sum(1) == 2).all()
        and not (pair & other).any(),
        "bad sites",
    )
    donors = torch.arange(n, device=z.device)

    def at(m):
        return src[..., 3840:][m].reshape(n, 2, 256)

    def put(m, x):
        value = src.clone()
        value[..., 3840:][m] = x.reshape(-1, 256)
        return value

    current = at(pair)
    for code in range(1, 8):
        data[f"f{code}"] = put(pair, current[donors ^ p.donor(0, code)])
    opposite = donors ^ 1
    original = at(other)
    alternative = original[opposite]
    data["other"] = put(other, alternative)
    scaled, diag = place.scale_like(
        original, alternative, current[opposite].float() - current.float()
    )
    data["scaled"] = put(other, scaled)
    log.append(diag)
    gate = mask[..., None] & (torch.arange(4096, device=z.device) >= 3840)
    data["window"] = torch.where(gate, src[opposite], src)
    data["without"] = torch.where(pair[..., None], src, data["window"])
    data["restore"] = torch.where(pair[..., None], data["f7"], data["without"])
    check(torch.equal(data["window"], data["restore"]), "failed head restoration")
    return torch.stack(list(data.values())).reshape_as(z)


@contextmanager
def intervention(attn, ctx, sets, *, log):
    check({30, 31}.issubset(sets["set"]), "wrong heads")
    called = []

    def hook(module, args):
        called.append(True)
        return (route(args[0], *ctx, log),)

    handle = attn.out_proj.register_forward_pre_hook(hook)
    try:
        yield
    finally:
        handle.remove()
    check(called == [True], "missed readout")


def run(experiment=p):
    log = []
    runner.run(
        **link.parser(),
        experiment=experiment,
        intervention=partial(intervention, log=log),
        prepare_region=lambda mask, b, tok: (mask, b["masks"]),
        diagnostics=log,
        build_batches=batches,
        launch=aligned.launch,
    )


if __name__ == "__main__":
    run()
