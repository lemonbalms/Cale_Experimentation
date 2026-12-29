"""Matched-norm controls on each side of a fixed-truth suffix exchange."""

from functools import partial

import torch

from experiments.cale import causal_contrast_gpu as split
from experiments.cale import causal_flow as p
from experiments.cale import causal_suffix_gpu as cue
from experiments.cale import relay_runtime
from experiments.cale.causal_stats import check

base = split.base


def partner(h):
    check(len(h) % 8 == 0, "missing suffix counterpart")
    return h[torch.arange(len(h), device=h.device) ^ 4]


def controls(states, diag, key, orig, edited, x, at):
    before = orig[x, at].flatten(2)
    after = edited[x, at].flatten(2)
    change = after.double() - before.double()
    check((change.flatten(1).norm(dim=1) > 0).all(), "empty change")
    for tag, step in (("a", 257), ("b", 911)):
        name = key + "_" + tag
        value, diag[name + "_error"] = base.line.gpu.matched(
            before, change.roll(step, -1), after
        )
        states[name] = orig.clone()
        states[name][x, at] = value.view_as(orig[x, at])


def source(h, diag):
    x, at = base.line.positions(diag, h.device, 2, 43)
    send = base.put(h, partner(h), x, at)
    states = {"send": send}
    controls(states, diag, "source", h, send, x, at)
    return states


def launch(h, b, lm, names, *, build=source):
    states = build(h, b["audit"])
    ids = b["x"].repeat(len(names), 1)
    return {
        "h": torch.cat([states.get(k, h) for k in names]),
        "x": ids,
        "kw": base.layout.st.prepare(lm, ids)[1],
        "mask": None,
    }


def transfer(z, diag):
    d = dict(zip(p.ARMS, z.chunk(len(p.ARMS)), strict=True))
    a, b = d["base"], d["send"]
    for k, v in d.items():
        if k not in ("send", "source_a", "source_b"):
            check(torch.equal(v, a), "early drift")
    x, at = base.line.positions(diag, z.device, 3, 37)
    for key, background, donor in (
        ("relay", a, b),
        ("cut", b, a),
        ("natural", a, partner(a)),
    ):
        d[key] = base.put(background, donor, x, at)
        controls(d, diag, key, background, d[key], x, at)
    d["recover"] = base.put(d["cut"], d["relay"], x, at)
    check(torch.equal(d["recover"], b), "not recovered")
    return torch.cat(list(d.values()))


def run(module=p, operation=transfer, start=launch):
    with relay_runtime.bounded():
        base.run(
            base.line.gpu.link.parser(),
            module,
            partial(split.hooks, operation=operation),
            start,
            build=partial(cue.batches, size=module.BATCH),
        )


if __name__ == "__main__":
    run()
