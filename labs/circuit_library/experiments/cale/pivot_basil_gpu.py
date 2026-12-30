"""Replay late controls using the intervention's measured displacement at each site."""

import torch

from experiments.cale import pivot_basil as plan
from experiments.cale import pivot_thyme_gpu as prior
from experiments.cale.causal_stats import check


def calibrated(before, after, donor, variant, moves):
    """Record one treatment turn per site and add it at each control's live origin."""
    if variant == "actual":
        check(not moves, "treatment must run once before controls")
        changed = prior.replace(before, after, donor, variant)
        moves["turn"] = prior.prior.lattice.quarter_turn(
            after.unflatten(1, (4, -1)), changed.unflatten(1, (4, -1))
        ).flatten(1)
        return changed
    check("turn" in moves and variant in ("plus", "minus"), "missing treatment")
    delta = moves["turn"]
    return (after.float() + (delta if variant == "plus" else -delta)).to(after.dtype)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    prior.run(
        **vars(prior.prior.g.iris.g.cli.cli().parse_args()),
        plan=plan,
        name="basil",
        number=549,
        transform=calibrated,
    )
