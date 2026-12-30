"""Distinguish one-dimensional transfer from a fixed translation."""

import torch

from experiments.cale import pivot_filament as p
from experiments.cale import pivot_filament_fit as fit
from experiments.cale import pivot_strand_gpu as s
from experiments.cale.causal_stats import check


def project(x, ids, panel, d):
    y = s.peer(x)
    left, right = [ord(c) - 33 for c in panel]
    check(
        bool(
            (
                ((ids == left) & (s.peer(ids) == right))
                | ((ids == right) & (s.peer(ids) == left))
            ).all()
        ),
        "pair",
    )
    u = d / d.norm()
    front, back, geometry = s.a.divide(x, y, u)
    shift = torch.where((ids == left)[:, None], -d, d)
    move = (x.double() + shift).to(x.dtype)
    undo = (y.double() - shift).to(y.dtype)
    check(s.peer(front).equal(back) and s.peer(move).equal(undo), "paired complements")
    arms = {
        p.NATIVE: x,
        p.FULL: y,
        "axis": front,
        "rest": back,
        "constant": move,
        "subtract": undo,
    }
    turns = {}
    for k in p.CONTROLS:
        if k in ("back", "reverse"):
            source, target = y, arms["rest" if k == "back" else "subtract"]
        else:
            source, target = x, arms[k]
        variants, turns[k] = s.rotate(source, target)
        arms.update({k + "." + sign: v for sign, v in variants.items()})
    return arms, {"turns": turns, "projection": geometry.tolist()}


def run(dest, packed, source, folder, job):
    data = fit.read(p.ROOT)

    def operate(layer, slots):
        def build(x, ids, i):
            panel = p.PANELS[i // 8]
            d = torch.tensor(
                data["vectors"][panel], device=x.device, dtype=torch.float64
            )
            arms, record = project(x, ids, panel, d)
            return arms, {**record, "digest": data["digest"]}

        for i, t in enumerate(slots):
            s.early(layer, t, i, p, build)

    s.base.execute(p, dest, packed, source, job, "filament", 415, "lattice", operate)


if __name__ == "__main__":
    run(**vars(s.g.cli.cli().parse_args()))
