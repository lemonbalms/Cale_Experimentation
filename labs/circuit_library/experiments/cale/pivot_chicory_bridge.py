"""Identify a serial contribution with a live mediator and both paths of the residual sum."""

from contextlib import contextmanager

import torch

from experiments.cale import pivot_chicory as p
from experiments.cale import pivot_chicory_prefix as pre
from experiments.cale.causal_stats import check
from experiments.cale.pivot_anise_math import match
from experiments.cale.pivot_mint_gpu import columns

prev = pre.prior.prev
st = prev.st
take = pre.prior.ledger.take


def rotated(x, y):
    # Match the actual move at each of the two endpoints after BF16 casting.
    d = y.double() - x.double()
    a, b = d.chunk(2, -1)
    v = torch.cat((b, -a), -1)
    arms = match(x.double(), torch.stack((d, v, -v)), x.dtype)
    check(arms[0].equal(y), "original displacement")
    moves = (arms.double() - x.double()).transpose(0, 1)
    gram = moves @ moves.transpose(1, 2)
    return arms, [gram[z::2].sum(0).tolist() for z in (0, 1)]


def coupling(original, induced, opposite):
    result = {}
    for k in p.HEADS:
        x, y, z = [row[:, columns(k)].double() for row in (original, induced, opposite)]
        d, c = y - x, z - x
        result[str(k)] = torch.stack(
            [d.square().sum(1), c.square().sum(1), (d * c).sum(1)], 1
        ).tolist()
    return result


def intervene(x, head, value):
    # The projection can receive a flat or batched tensor.
    check(
        head in p.HEADS
        and x.shape[-1] == 4096
        and value.shape == (64, 128)
        and value.dtype == x.dtype,
        "head layout",
    )
    out = x.contiguous().clone()
    out.view(64, 64, 4096)[:, -1, columns(head)] = value
    return out


def compose(src, writes):
    return (src + writes["attention"]) + writes["mlp"]


@contextmanager
def reuse(layer):
    grid = layer.mlp.experts
    # Reuse only first 63 tokens, checking route IDs, inputs and gains on every call.
    layer.mlp.experts = prev.ReusePrefix(grid)
    try:
        yield
    finally:
        layer.mlp.experts = grid


def permute(layer, t):
    captured = []

    def observe(_, args):
        captured.append(prev.last(args[0]).roll(-17, 0))

    with layer.linear_attn.out_proj.register_forward_pre_hook(observe):
        rolled = st.forward(layer, t["b"][1], t["input"]["y"].roll(17, 0))
    check(len(captured) == 1, "one projection")
    t["permuted"] = rolled.roll(-17, 0)
    t["head"] = captured[0]


def source(data, other):
    return (data["start"] + other["attention"]) + data["mlp"]


def bridge(layer, t, other):
    check(
        t["n"] ^ 1 == other["n"]
        and t["b"][0]["x"][:, 40:56:3].equal(other["b"][0]["x"][:, 40:56:3]),
        "paired list",
    )
    data = t["input"]
    x = data["y"].cuda()
    changed = source(data, other["input"]).cuda()
    check(source(data, data).equal(data["y"][:, -1]), "source restore")
    geo = {}
    moves, geo["source"] = rotated(x[:, -1], changed)
    states = {}
    bases = {}
    inputs = {}
    ref = t.pop("permuted")
    with reuse(layer):
        for name, new in zip(p.INPUTS, (x[:, -1], *moves), strict=True):
            cache = []

            def observe(_, args, cache=cache):
                cache.append(prev.last(args[0]).clone())

            h = prev.old.replace_last(x, new)
            with layer.linear_attn.out_proj.register_forward_pre_hook(observe):
                y, r = take(layer, t["b"][0], h, False)
            check(y[:, :-1].equal(ref[:, :-1]) and len(cache) == 1, "base prefix")
            inputs[name] = cache[0]
            states[name] = y[:, -1].clone()
            bases[name] = r
            check(compose(new, r).equal(states[name]), "residual reconstruction")
            if name == "native":
                check(
                    ref.equal(y) and t["head"].equal(inputs[name]), "permuted layer 36"
                )
            else:
                suffix = {"swap": "", "right": "R", "left": "L"}[name]
                states["carry" + suffix] = compose(new, bases["native"])
                states["relay" + suffix] = compose(x[:, -1], r)
        cue = other["head"]
        obs = coupling(inputs["native"], inputs["swap"], cue)

        def run(base, k, block):
            seen = []

            def replace(_, args):
                u = args[0]
                check(prev.last(u).equal(inputs[base]), "fixed pre-projection vector")
                seen.append(True)
                return (intervene(u, k, block), *args[1:])

            with layer.linear_attn.out_proj.register_forward_pre_hook(replace):
                y = st.forward(
                    layer, t["b"][0], prev.old.replace_last(x, bases[base]["start"])
                )
            check(len(seen) == 1 and y[:, :-1].equal(ref[:, :-1]), "isolated mediator")
            return y[:, -1].clone()

        for kind, base, donor in [
            ("put", "native", inputs["swap"]),
            ("hold", "swap", inputs["native"]),
            ("cue", "native", cue),
        ]:
            start = inputs[base][:, columns(22)]
            controls, geo[kind] = rotated(start, donor[:, columns(22)])
            for suffix, arm in zip(
                ("" if kind == "cue" else "22", "R", "L"), controls, strict=True
            ):
                states[kind + suffix] = run(base, 22, arm)
            if kind != "cue":
                for k in (21, 23):
                    states[kind + str(k)] = run(base, k, donor[:, columns(k)])
                check(
                    run(base, 22, start).equal(states[base]),
                    "restore mediator endpoint",
                )
        restored = st.forward(layer, t["b"][0], x)
        check(restored.equal(ref), "layer 36 recovery")
    check(set(states) == set(p.NAMES), "all interventions")
    t["y"] = ref.cpu()
    t["last"] = {k: v.cpu() for k, v in states.items()}
    t["frozen"] = t["last"].copy()
    t["out"] = {"geometry": geo, "coupling": obs, "checked": len(states)}
