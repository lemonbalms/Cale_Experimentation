"""Causal validation of frozen head groups and expert contributions."""

from functools import partial

import torch

from experiments.cale import causal_bundle as p
from experiments.cale import causal_headmap_gpu as scan
from experiments.cale import causal_junction_gpu as junction
from experiments.cale.causal_stats import check

base = scan.base


def initial(k):
    return junction.initial(k) or k.startswith("replay_")


def write(data, x, at, cols, key, orig, new, diag, shift):
    """Edit only indicated columns and match actual difference on this background."""
    plus, noise = ("put", "noise") if orig == "base" else ("hold", "sham")
    dest, control = plus + "_" + key, noise + "_" + key
    old = data[orig]
    check(
        torch.equal(data[dest], old) and torch.equal(data[control], old),
        "upstream edit",
    )
    src = old[x, at, cols]
    direction = (new.float() - src.float()).roll(shift, -1)
    sham, diag[control + "_error"] = base.line.gpu.matched(src, direction, new)
    data[dest][x, at, cols] = new
    data[control][x, at, cols] = sham


def head(z, diag, *, sets):
    data = scan.split(z.clone(), p.ARMS)
    x, at = base.line.positions(diag, z.device, 3, 24)
    for k in p.HEADS:
        cols = torch.tensor(sets[k], device=z.device)[:, None] * 128 + torch.arange(
            128, device=z.device
        )
        cols = cols.flatten()
        xx, tt = x[..., None], at[..., None]
        for orig, donor in (("base", "send"), ("send", "base")):
            write(data, xx, tt, cols, k, orig, data[donor][xx, tt, cols], diag, 37)
        if k == "h4":
            replay = data["hold_h4"].clone()
            replay[xx, tt, cols] = data["put_h4"][xx, tt, cols]
            check(torch.equal(replay, data["send"]), "head recovery failed")
            data["replay_h4"] = replay
    return torch.cat(list(data.values()))


def mixed(a, ia, b, ib, ids):
    def parts(values, index):
        mask = (index[..., None] == ids).any(-1)[..., None]
        values = values.float()
        return (values * ~mask).sum(2), (values * mask).sum(2)

    rest_a, set_a = parts(a, ia)
    rest_b, set_b = parts(b, ib)
    return rest_a + set_b, rest_b + set_a, rest_b + set_b


def observe(a, ia, b, ib, diag, *, sets):
    check("_swap" not in diag, "stale observer")
    diag["_swap"] = {
        "base": a.sum(2),
        "send": b.sum(2),
        **{
            k: mixed(a, ia, b, ib, torch.tensor(sets[k], device=a.device))
            for k in p.EXPERTS
        },
    }


def aggregate(z, diag):
    tensors = diag.pop("_swap")
    data = scan.split(
        z.clone().view(len(p.ARMS) * len(diag["offsets"]), -1, z.shape[-1]), p.ARMS
    )
    x, at = base.line.positions(diag, z.device, 3, 24)
    for orig in ("base", "send"):
        check(
            torch.equal(tensors[orig].to(z.dtype), data[orig][x, at]),
            "expert sum mismatch",
        )
    for k in p.EXPERTS:
        put, hold, replay = tensors[k]
        for orig, values in (("base", put), ("send", hold)):
            val = values.to(z.dtype)
            diag[k + "_" + orig] = (val != data[orig][x, at]).any(-1).sum(1).tolist()
            write(data, x, at, slice(None), k, orig, val, diag, 257)
        if k == "e16":
            copy = data["hold_e16"].clone()
            copy[x, at] = replay.to(z.dtype)
            check(torch.equal(copy, data["send"]), "expert recovery failed")
            data["replay_e16"] = copy
    return torch.cat(list(data.values())).view_as(z)


def run(args):
    sets = p.subsets(args["out"].parent)
    hook = partial(
        scan.intercept,
        arms=p.ARMS,
        head=partial(head, sets=sets),
        observe=partial(observe, sets=sets),
        aggregate=aggregate,
    )
    base.run(args, p, hook, partial(base.launch, initial=initial))


if __name__ == "__main__":
    run(base.line.gpu.link.parser())
