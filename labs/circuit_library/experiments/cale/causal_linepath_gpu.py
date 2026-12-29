"""Relay only changes caused by the L19 swap, never a fresh donor at L23."""

from contextlib import contextmanager

import torch

from experiments.cale import causal_linepath as p
from experiments.cale import causal_partition_gpu as layout
from experiments.cale import causal_project_gpu as gpu
from experiments.cale.causal_stats import check

MODIFIED = ("send", "hold", "replay", "drop", "restore")


def split(x):
    return dict(zip(p.ARMS, x.chunk(len(p.ARMS)), strict=True))


def positions(diag, device, span, size):
    x = torch.arange(len(diag["offsets"]), device=device)[:, None]
    start = torch.tensor([v[span] for v in diag["offsets"]], device=device)
    at = start[:, None] + torch.arange(size, device=device)
    return x, at


def launch(h, b, lm, names):
    diag = b["audit"]
    x, at = positions(diag, h.device, 2, 19)
    paired = h[[1, 0, 3, 2]]
    send = h.clone()
    send[x, at] = paired[x, at]
    rotation, diag["source_error"] = layout.seam.controls(h, paired, x, at)
    z = b["x"].repeat(len(names), 1)
    return {
        "h": torch.cat(
            [
                send if k in MODIFIED else rotation if k == "rotated" else h
                for k in names
            ]
        ),
        "x": z,
        "kw": layout.st.prepare(lm, z)[1],
        "mask": None,
    }


def axis(z, diag, u, rand):
    data = split(z)
    orig, swap = data["base"], data["send"]
    for k, v in data.items():
        if k != "rotated":
            check(torch.equal(v, swap if k in MODIFIED else orig), "early drift")
    x, at = positions(diag, z.device, 3, 24)
    digits = at[:, 4:23:6]

    def read(v):
        return v[x, digits, 3840:].double()

    a, b = read(orig), read(swap)
    check(a.shape == (4, 4, 256), "wrong heads")
    delta = b - a
    component = (delta @ u)[..., None] * u
    other = delta - component
    via = (a + component).to(z.dtype)
    ctrl, diag["axis_error"] = gpu.matched(
        a.to(z.dtype), component.norm(dim=2, keepdim=True) * rand, via
    )
    rebuilt = a + (other + component)
    tiny = rebuilt.abs() <= 32 * torch.finfo(torch.float64).eps * (
        a.abs() + other.abs() + component.abs()
    )
    for k, value in (
        ("via", via),
        ("axis_ctrl", ctrl),
        ("hold", a + other),
        ("replay", rebuilt.masked_fill(tiny, 0)),
    ):
        v = data[k].clone()
        v[x, digits, 3840:] = value.to(z.dtype)
        data[k] = v
    check(torch.equal(data["replay"], swap), "replay drift")
    return torch.cat(list(data.values()))


def relay(z, diag):
    data = split(z)
    orig, swap = data["base"], data["send"]
    x, at = positions(diag, z.device, 3, 24)

    def put(background, donor):
        value = background.clone()
        value[x, at] = donor[x, at]
        return value

    check(
        torch.equal(data["replay"], swap)
        and torch.equal(data["drop"], swap)
        and torch.equal(data["restore"], swap),
        "input drift",
    )
    for k, donor in (
        ("relay", "send"),
        ("relay_hold", "hold"),
        ("relay_via", "via"),
        ("relay_axis_ctrl", "axis_ctrl"),
    ):
        check(torch.equal(orig, data[k]), "clean drift")
        data[k] = put(orig, data[donor])
    data["drop"] = put(swap, orig)
    data["restore"] = put(data["drop"], data["relay"])
    check(torch.equal(data["restore"], swap), "incomplete row replay")
    for k, donor in (("ctrl", "relay"), ("relay_ctrl", "relay_via")):
        data[k], diag[k + "_error"] = layout.seam.controls(orig, data[donor], x, at)
    return torch.cat(list(data.values()))


@contextmanager
def intervention(attn, ctx, sets):
    _, b, (basis, rand) = ctx
    check({30, 31}.issubset(sets["set"]), "missing heads")
    calls = []

    def before(module, args):
        calls.append(True)
        return (axis(args[0], b["audit"], basis[0], rand),)

    hook = attn.out_proj.register_forward_pre_hook(before)
    try:
        yield
    finally:
        hook.remove()
    check(calls == [True], "missing projection")


@contextmanager
def downstream(layer, i, b):
    if i != 23:
        yield
        return
    calls = []

    def after(module, args, out):
        calls.append(True)
        return relay(out, b["audit"])

    hook = layer.register_forward_hook(after)
    try:
        yield
    finally:
        hook.remove()
    check(calls == [True], "missing L23")


def run(args):
    log = []
    context = gpu.context(args["out"].parent, p, 4)

    def prepare(mask, b, tok):
        log.append(b["audit"])
        return context(mask, b, tok)

    gpu.gate.run(
        **args,
        experiment=p,
        intervention=intervention,
        prepare_region=prepare,
        diagnostics=log,
        build_batches=layout.batches,
        launch=launch,
        downstream=downstream,
    )


if __name__ == "__main__":
    run(gpu.link.parser())
