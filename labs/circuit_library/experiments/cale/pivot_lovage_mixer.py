"""Reconstruct the final four-stream readout and change its inputs independently."""

import torch

from experiments.cale import pivot_lovage as p
from experiments.cale import pivot_mixer_gpu as m
from experiments.cale.causal_stats import check


def freeze(y, target):
    # A native miss uses its winner. A native hit uses its actual runner-up.
    scores, ids = y.topk(2)
    alt = torch.where(ids[:, 0] == target, ids[:, 1], ids[:, 0])
    multiplicity = (y == scores[:, 1, None]).sum(1)
    check((alt != target).all() and (multiplicity >= 1).all(), "frozen alternative")
    return alt, multiplicity.tolist()


def pack(y, index):
    check(torch.isfinite(y).all(), "finite")
    vals, ids = y.topk(2)
    return torch.cat(
        [y.gather(1, index).float(), ids.float(), vals.float()], 1
    ).tolist()


def terms(a, scale):
    x, r, g = a
    return (m.transform(x, r, scale) * g).reshape_as(x)


def swap(x, y, i):
    z = x.clone()
    z[:, :, i] = y[:, :, i]
    return z


def projection(u, v, w):
    x = u.double()
    delta = v.double() - x
    r = w.double()
    direction = r / r.norm()
    part = (delta @ direction)[:, None] * direction
    check(
        torch.isfinite(part).all() and ((delta - part) @ direction).abs().max() < 1e-9,
        "projection",
    )
    z = (x + part).to(u.dtype)
    held = (v.double() - part).to(v.dtype)
    stats = torch.stack(
        [
            t.square().sum(1)
            for t in (
                delta,
                part,
                z.double() - x - part,
                held.double() - v.double() + part,
            )
        ],
        1,
    )
    return z, held, stats.tolist()


def vectors(u, v, weights, w):
    scale = weights[0]
    a, b = m.parts(u, weights), m.parts(v, weights)
    z = {str(i): m.cross(a, b, scale, i) for i in range(8)}
    x, y = terms(a, scale), terms(b, scale)
    for source, k in ((x, "0"), (y, "7")):
        check(source.mean(2).squeeze(1).equal(z[k]), "stream endpoints")
    for j, s in enumerate(p.STREAMS):
        for prefix, h, t, n, g in [("+", a[0], b[0], x, y), ("-", b[0], a[0], y, x)]:
            z[prefix + "raw" + s] = m.blend(swap(h, t, j), a[1], a[2], scale)
            z[prefix + "mix" + s] = swap(n, g, j).mean(2).squeeze(1)
    z["+axis"], z["-axis"], stats = projection(z["0"], z["7"], w)
    return z, stats


def switch(y, alt, idx=33):
    x = y.clone()
    x[:, idx] = alt[:, idx]
    return x


def probe(lm, head, weights, u, v, index):
    z, stats = vectors(u, v, weights, head.weight[33])
    scores = {}

    def read(x):
        return head(x[:, None]).squeeze(1)

    for key, h in (("0", u), ("7", v)):
        full = lm.hyper_connection_mixer(h[:, None]).squeeze(1)
        check(z[key].equal(full) and read(z[key]).equal(read(full)), "detached readout")
    a, b = read(z["0"]), read(z["7"])
    # A single row sees the alternate feature vector, all other rows keep their input.
    x, y = switch(a, b), switch(b, a)
    check(switch(x, a).equal(a) and switch(y, b).equal(b), "restore B row")
    scores["+Brow"] = pack(x, index)
    scores["-Brow"] = pack(y, index)
    for key, row in z.items():
        scores[key] = pack(read(row), index)
    return scores, stats
