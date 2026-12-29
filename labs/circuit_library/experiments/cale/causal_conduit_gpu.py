"""Co-batch single-site transplants and route only the affected L23 line."""

from contextlib import contextmanager
from functools import partial

import torch

from experiments.cale import causal_conduit as p
from experiments.cale import causal_linepath_gpu as line
from experiments.cale import causal_partition_gpu as layout
from experiments.cale.causal_stats import check


def swapped(k):
    return k in ("send", "drop", "restore") or k.startswith("hold_")


def launch(h, b, lm, names, *, initial=swapped):
    diag = b["audit"]
    x, at = line.positions(diag, h.device, 2, 19)
    other = h[torch.arange(len(h), device=h.device) ^ 1]
    send = h.clone()
    send[x, at] = other[x, at]
    rot, diag["source_error"] = layout.seam.controls(h, other, x, at)
    ids = b["x"].repeat(len(names), 1)
    return {
        "h": torch.cat(
            [rot if k == "rotated" else send if initial(k) else h for k in names]
        ),
        "x": ids,
        "kw": layout.st.prepare(lm, ids)[1],
        "mask": None,
    }


def put(background, donor, x, at):
    v = background.clone()
    v[x, at] = donor[x, at]
    return v


def finish(data, diag, keys):
    base, send = data["base"], data["send"]
    x, at = line.positions(diag, base.device, 3, 24)
    check(
        torch.equal(data["relay"], base)
        and torch.equal(data["drop"], send)
        and torch.equal(data["restore"], send),
        "reference drift",
    )
    data["relay"] = put(base, send, x, at)
    data["drop"] = put(send, base, x, at)
    data["restore"] = put(data["drop"], data["relay"], x, at)
    data["ctrl"], diag["ctrl_error"] = layout.seam.controls(base, send, x, at)
    check(torch.equal(data["restore"], send), "reconstruction")
    for k in keys:
        data[k] = put(base, data[k], x, at)
    return torch.cat(list(data.values()))


def transfer(z, diag, cell):
    data = dict(zip(p.ARMS, z.chunk(len(p.ARMS)), strict=True))
    x, at = line.positions(diag, z.device, 3, 24)
    a, b = data["base"], data["send"]
    plus, minus = "put_" + cell, "hold_" + cell
    check(
        torch.equal(data[plus], a) and torch.equal(data[minus], b), "premature transfer"
    )
    data[plus] = put(a, b, x, at)
    data[minus] = put(b, a, x, at)
    if cell == "state23":
        return finish(data, diag, p.ARMS[len(p.REFERENCE) :])
    return torch.cat(list(data.values()))


def attention(layer):
    return (
        layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
    )


@contextmanager
def hooks(layer, i, b, *, log, operation=transfer):
    if i > 23:
        yield
        return
    diag = b["audit"]
    if i == 20:
        log.append(diag)
    calls = []

    def change(kind):
        def hook(module, args, out):
            calls.append(kind)
            if isinstance(out, tuple):
                return (operation(out[0], diag, kind + str(i)), *out[1:])
            return operation(out, diag, kind + str(i))

        return hook

    handles = [
        module.register_forward_hook(change(kind))
        for kind, module in zip(
            p.KINDS, (attention(layer), layer.mlp, layer), strict=True
        )
    ]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
    check(tuple(calls) == p.KINDS, "incorrect module order")


def run(args, experiment=p, intervention=hooks, start=launch, build=layout.batches):
    log = []
    line.gpu.gate.run(
        **args,
        experiment=experiment,
        intervention=None,
        branch_hook=partial(intervention, log=log),
        diagnostics=log,
        build_batches=build,
        launch=start,
    )


if __name__ == "__main__":
    run(line.gpu.link.parser())
