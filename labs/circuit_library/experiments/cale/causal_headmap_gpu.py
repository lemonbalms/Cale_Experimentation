"""Trace individual L21 readouts and align L22 routes by identity."""

from contextlib import contextmanager

import torch

from experiments.cale import causal_conduit_gpu as base
from experiments.cale import causal_headmap as p
from experiments.cale.causal_stats import check


def batches(rows, lm, tok, phase):
    rows, blocks = base.layout.batches(rows, lm, tok, phase)
    pairs = []
    for b in blocks:
        for j in (0, 2):
            cut = slice(j, j + 2)
            x, ids = b["x"][cut], b["ids"][cut]
            h, kw = base.layout.st.prepare(lm, x)
            pairs.append(
                {
                    "x": x,
                    "ids": ids,
                    "last": b["last"][cut],
                    "initial": h,
                    "kw": kw,
                    "audit": {"ids": ids, "offsets": b["audit"]["offsets"][cut]},
                }
            )
    return rows, pairs


def split(t, arms):
    return dict(zip(arms, t.chunk(len(arms)), strict=True))


def transfer(z, diag):
    data = split(z.clone(), p.ARMS)
    x, at = base.line.positions(diag, z.device, 3, 24)
    a, b = data["base"], data["send"]
    check(z.ndim == 3 and z.shape[-1] == 4096, "head layout")
    for i in (*p.HEADS, "all"):
        cols = slice(None) if i == "all" else slice(i * 128, (i + 1) * 128)
        for op, s, d in (("put", a, b), ("hold", b, a)):
            out = data[op + "_" + str(i)]
            check(torch.equal(out, s), "premature head change")
            out[x, at, cols] = d[x, at, cols]
    return torch.cat(list(data.values()))


def energy(a, ia, b, ib):
    """Count each expert once even if its rank or the top-k set changes."""
    same = ia[..., :, None] == ib[..., None, :]
    paired = b.gather(2, same.long().argmax(-1)[..., None].expand_as(a))
    da = (a.float() - paired.float() * same.any(-1)[..., None]).square().sum(-1)
    db = b.float().square().sum(-1) * (~same.any(-2))
    total = torch.zeros(256, dtype=torch.float64)
    for ids, v in ((ia, da), (ib, db)):
        total.index_add_(0, ids.flatten().cpu().long(), v.flatten().cpu().double())
    return total.tolist()


def routed(y, index, weights, diag, arms):
    n = len(diag["offsets"])
    x, at = base.line.positions(diag, y.device, 3, 24)
    check(
        y.shape[1:] == (8, 2048) and weights.shape == index.shape == y.shape[:2],
        "expert layout",
    )

    def row(t, i):
        return t.view(len(arms), n, -1, *t.shape[1:])[i, x, at]

    result = []
    for k in ("base", "send"):
        i = arms.index(k)
        result.extend((row(y, i) * row(weights, i).unsqueeze(-1), row(index, i)))
    return tuple(result)


@contextmanager
def intercept(layer, i, b, *, log, arms, head, observe, aggregate=None):
    diag = b["audit"]
    if i == 20:
        log.append(diag)
    if i not in (21, 22, 23):
        yield
        return
    calls = []

    def pre(module, args):
        calls.append("head")
        return (head(args[0], diag),)

    def routes(y, index, weights):
        calls.append("routes")
        observe(*routed(y, index, weights, diag, arms), diag)

    def post(module, args, z):
        calls.append("sum")
        return aggregate(z, diag)

    def finish(module, args, z):
        calls.append("relay")
        return base.finish(split(z, arms), diag, arms[len(p.prior.prior.REFERENCE) :])

    handles = []
    if i == 21:
        handles.append(layer.linear_attn.out_proj.register_forward_pre_hook(pre))
    elif i == 22:
        ex = layer.mlp.experts
        check(ex.observe_routes is None, "overlapping route observers")
        if aggregate is not None:
            handles.append(ex.register_forward_hook(post))
        ex.observe_routes = routes
    else:
        handles.append(layer.register_forward_hook(finish))
    try:
        yield
    finally:
        if i == 22:
            ex.observe_routes = None
        for handle in handles:
            handle.remove()
    check(
        calls
        == {
            21: ["head"],
            22: ["routes"] + ([] if aggregate is None else ["sum"]),
            23: ["relay"],
        }[i],
        "component order",
    )


def observe(a, ia, b, ib, diag):
    diag["energy"] = energy(a, ia, b, ib)


def run(args):
    from functools import partial

    p.layers(args["out"].parent)
    hook = partial(intercept, arms=p.ARMS, head=transfer, observe=observe)
    base.run(args, p, hook, build=batches)


if __name__ == "__main__":
    run(base.line.gpu.link.parser())
