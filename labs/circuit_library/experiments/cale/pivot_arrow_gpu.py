"""Interchange two complementary parts of head 5 and probe the fixed B-D readout."""

import random

import torch

from experiments.cale import pivot_arrow as p
from experiments.cale import pivot_chord_gpu as chord
from experiments.cale import pivot_lattice_gpu as lattice
from experiments.cale import pivot_ruler_gpu as base
from experiments.cale import preflight
from experiments.cale.causal_stats import check

g = base.g


def directions(root):
    path = root / "pivot-ruler.json"
    check(g.port.capture.file_hash(path) == p.AXES, "403 reference")
    axes = preflight.read(path)["axes"]
    u = chord.predict(axes)[:, 0]
    common = torch.tensor([axes["JB"], axes["JD"]], dtype=torch.float64).sum(0)
    rng = random.Random(p.SEED)
    r = torch.tensor(rng.choices([-1.0, 1.0], k=128), dtype=u.dtype)
    r = r - u.dot(r) * u
    return torch.stack((u, common / common.norm(), r / r.norm()))


def peer(x):
    return x.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)


def metrics(x, *ys):
    return torch.stack([(y.double() - x.double()) for y in ys], 1)


def gram(d):
    return torch.bmm(d, d.transpose(1, 2))


def rotate(x, changed):
    controls = lattice.rotate(x, changed)
    a, b = controls["plus"], controls["minus"]
    return a, b, gram(metrics(x, changed, a, b))


def divide(x, y, u):
    d = y.double() - x.double()
    z = d @ u
    shift = z[:, None] * u
    remainder = d - shift
    check(
        torch.allclose(remainder @ u, torch.zeros_like(z), rtol=0, atol=1e-10),
        "orthogonal",
    )
    a = (x.double() + shift).to(x.dtype)
    b = (y.double() - shift).to(x.dtype)
    check(
        torch.allclose(x.double() + shift + remainder, y.double(), atol=1e-12, rtol=0),
        "full exchange",
    )
    geometry = torch.stack(
        (
            d.square().sum(1),
            z,
            (a.double() - x.double() - shift).norm(dim=1),
            (b.double() - y.double() + shift).norm(dim=1),
        ),
        1,
    )
    return a, b, geometry


def changes(x, axes):
    u, c, r = axes
    y = peer(x)
    a, b, geometry = divide(x, y, u)
    check(peer(a).equal(b), "complement")
    plus, minus, front = rotate(x, a)
    pa, ma, back = rotate(y, b)
    fixed = []
    cov = []
    for sign in (1, -1):
        z = [(x.double() + sign * v).to(x.dtype) for v in (u, c, r)]
        cov.append(gram(metrics(x, *z)))
        fixed.append(z)
    edits = dict(
        zip(
            p.ARMS,
            [
                x,
                y,
                a,
                b,
                plus,
                minus,
                pa,
                ma,
                *[z for pair in zip(*fixed, strict=True) for z in pair],
            ],
            strict=True,
        )
    )
    return edits, {
        "decomposition": geometry.tolist(),
        "turns": torch.stack((front, back), 1).tolist(),
        "probes": torch.stack(cov, 1).tolist(),
    }


def apply(layer, t, edits, record):
    grid = layer.mlp.experts
    layer.mlp.experts = base.cube.prior.ReusePrefix(grid)
    heads = t["heads"]
    check(
        edits["native.clean"].equal(heads[:, 5])
        and edits["native.swap"].equal(peer(heads[:, 5])),
        "exchange labels",
    )
    tails = {}

    def run(replacement):
        def intervene(_, args):
            x = args[0]
            z = x.clone().reshape(64, 64, 32, 128)
            check(z[:, -1].equal(heads), "unmodified heads")
            z[:, -1, 5] = replacement
            return (z.reshape_as(x),)

        with layer.linear_attn.out_proj.register_forward_pre_hook(intervene):
            return g.st.forward(layer, t["b"][0], t["states"]["clean"])

    try:
        original = None
        for key, x in edits.items():
            y = run(x)
            if original is None:
                check(
                    key == "native.clean" and y.roll(17, 0).cpu().equal(t["roll"]),
                    "permuted 38",
                )
                original = y
            check(y[:, :-1].equal(original[:, :-1]), "prefix 38")
            tails[key] = y[:, -1].cpu()
        recovered = peer(edits["native.swap"])
        check(recovered.equal(heads[:, 5]), "inverse")
        restored = run(recovered)
        check(restored.equal(original), "restored 38")
        tails["undo.undo"] = restored[:, -1].cpu()
        t.update(record=record, tails=tails, states={"clean": original.cpu()})
    finally:
        layer.mlp.experts = grid


def run(dest, packed, source, folder, job):
    axes = directions(p.ROOT)

    def operate(layer, slots):
        for t in slots:
            x = t["heads"][:, 5]
            apply(layer, t, *changes(x, axes.to(x.device)))

    base.execute(p, dest, packed, source, job, "arrow", 407, "lattice", operate)


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
