"""Independently check the full splice, then replay the two positions in one pass."""

from functools import partial

import torch

from experiments.cale import pivot_littoral_gpu as last
from experiments.cale import pivot_newline as p
from experiments.cale import pivot_newline_verify as verify
from experiments.cale.causal_stats import check

core = last.prior


def verify_pairs(x, y):
    n = 0
    for pair, positions in (
        ("early", (34, 38)),
        ("markers", (59, 60)),
        ("late", (58, 61)),
    ):
        for a, b in ((x, y), (y, x)):
            manual = a.clone()
            for i in positions:
                manual[:, i] = b[:, i]
            for src, donor, site in ((a, b, pair), (b, a, "no_" + pair)):
                trial = core.splice(src, donor, site, p)
                check(last.bits(trial).equal(last.bits(manual)), "pair identity")
                n += 1
    return n


def inspect(att, pair, snapshots):
    checks = last.inspect(att, pair, snapshots)
    a, b = snapshots
    checks["pairSplices"] = sum(verify_pairs(a[key], b[key]) for key in ("k", "v"))
    return checks


def replay_pair(layer, pair, operators, head, job):
    core.replay_pair(
        layer,
        pair,
        operators,
        head,
        job,
        design=p,
        inspect_pair=partial(inspect, layer.self_attn),
    )


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    core.shared.run(
        **vars(core.shared.port.cli.cli().parse_args()),
        design=p,
        inputs=verify.INPUTS,
        tokens=verify.TOKENS,
        replay_pair=replay_pair,
    )
