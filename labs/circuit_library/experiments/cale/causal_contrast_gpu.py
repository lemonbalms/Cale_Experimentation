"""Intervene on the contributions of the two endpoint blocks to the relay."""

from contextlib import contextmanager
from functools import partial

import torch

from experiments.cale import causal_conduit_gpu as base
from experiments.cale import causal_contrast as p
from experiments.cale import causal_headsite_gpu as site
from experiments.cale.causal_stats import check


def batches(rows, lm, tok, phase):
    rows, blocks = site.batches(rows, lm, tok, phase)
    for j, b in enumerate(blocks):
        b["audit"]["endpoints"] = [
            [r["mirror"], r["gold"]] for r in rows[4 * j : 4 * j + 4]
        ]
    return rows, blocks


def decompose(delta, ends):
    blocks = delta.unflatten(1, (4, 6))
    x = torch.arange(len(blocks), device=delta.device)
    left, right = torch.tensor(ends, device=delta.device).T
    check(
        ((left != right) & (left >= 0) & (right >= 0) & (left < 4) & (right < 4)).all(),
        "endpoints",
    )
    l, r = blocks[x, left], blocks[x, right]
    mean = (r + l) / 2
    half = (r - l) / 2
    common = torch.zeros_like(blocks)
    opposite = torch.zeros_like(blocks)
    other = blocks.clone()
    common[x, right] = common[x, left] = mean
    opposite[x, right], opposite[x, left] = half, -half
    other[x, right] = other[x, left] = 0
    return {
        k: z.flatten(1, 2)
        for k, z in zip(p.PARTS, (opposite, common, other), strict=True)
    }


def control(source, target, diag, key):
    shift = target.double() - source.double()
    value, diag[key + "_error"] = base.line.gpu.matched(
        source, shift.roll(257, -1), target
    )
    return value


def edits(clean, full, parts, diag):
    delta = full.double() - clean.double()
    check(
        torch.allclose(sum(parts.values()), delta, rtol=0, atol=1e-12), "decomposition"
    )
    diag["energy"] = {}
    for k, v in parts.items():
        diag["energy"][k] = (
            v.square().sum((1, 2)) / delta.square().sum((1, 2))
        ).tolist()
        alone = (clean.double() + v).to(clean.dtype)
        rest = clean.double() + sum(w for j, w in parts.items() if j != k)
        hold = rest.to(clean.dtype)
        replay = (rest + v).to(clean.dtype)
        check(torch.equal(replay, full), "component recovery")
        yield "put_" + k, alone
        yield "hold_" + k, hold
        yield "noise_" + k, control(clean, alone, diag, "noise_" + k)
        yield "sham_" + k, control(full, hold, diag, "sham_" + k)
        yield "replay_" + k, replay


def apply(z, diag, experiment=p, make=decompose, intervene=edits):
    data = dict(zip(experiment.ARMS, z.chunk(len(experiment.ARMS)), strict=True))
    x, at = base.line.positions(diag, z.device, 3, 24)
    a = data["base"]
    clean, full = (data[k][x, at].flatten(2) for k in ("base", "send"))
    parts = make(full.double() - clean.double(), diag["endpoints"])
    visited = []
    for name, v in intervene(clean, full, parts, diag):
        check(torch.equal(data[name], a), "dirty background")
        visited.append(name)
        data[name] = a.clone()
        data[name][x, at] = v.view_as(a[x, at])
    check(tuple(visited) == experiment.ARMS[len(p.design.REFERENCE) :], "edit order")
    return base.finish(data, diag, ())


@contextmanager
def hooks(layer, i, b, *, log, operation=apply):
    diag = b["audit"]
    if i == 20:
        log.append(diag)
    if i != 23:
        yield
        return
    called = []

    def post(m, args, z):
        called.append(True)
        return operation(z, diag)

    handle = layer.register_forward_hook(post)
    try:
        yield
    finally:
        handle.remove()
    check(len(called) == 1, "missing L23")


def run(experiment=p, operation=apply, build=batches):
    from experiments.cale import relay_runtime

    with relay_runtime.bounded():
        base.run(
            base.line.gpu.link.parser(),
            experiment,
            partial(hooks, operation=operation),
            partial(base.launch, initial=lambda k: k in ("send", "drop", "restore")),
            build=build,
        )


if __name__ == "__main__":
    run()
