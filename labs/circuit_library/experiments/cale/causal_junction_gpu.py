"""Check both directions against matched rotations before a selective relay."""

from functools import partial

import torch

from experiments.cale import causal_conduit_gpu as base
from experiments.cale import causal_junction as p
from experiments.cale.causal_stats import check


def initial(k):
    return base.swapped(k) or k.startswith("sham_")


def change(z, diag, cell, *, sites):
    data = dict(zip(p.ARMS, z.chunk(len(p.ARMS)), strict=True))
    a, b = data["base"], data["send"]
    if cell in sites.values():
        x, at = base.line.positions(diag, z.device, 3, 24)
        name = next(k for k, v in sites.items() if v == cell)
        for op, source, donor in (("put", a, b), ("hold", b, a)):
            key = op + "_" + name
            check(torch.equal(data[key], source), "unintended upstream edit")
            data[key] = base.put(source, donor, x, at)
            for k, members in p.GROUPS.items():
                if name in members:
                    k2 = op + "_" + k
                    data[k2] = base.put(data[k2], donor, x, at)
        for op, source, donor in (("noise", a, b), ("sham", b, a)):
            key = op + "_" + name
            check(torch.equal(data[key], source), "control drift")
            data[key], diag[key + "_error"] = base.layout.seam.controls(
                source, donor, x, at
            )
        return torch.cat(list(data.values()))
    if cell == "state23":
        return base.finish(data, diag, p.ARMS[len(p.prior.REFERENCE) :])
    return z


def run(args):
    sites = p.selected(args["out"].parent)
    hook = partial(base.hooks, operation=partial(change, sites=sites))
    base.run(args, p, hook, partial(base.launch, initial=initial))


if __name__ == "__main__":
    run(base.line.gpu.link.parser())
