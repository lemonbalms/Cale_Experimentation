"""Orthogonal block projections with unchanged write and matched recovery controls."""

import torch

from experiments.cale import pivot_filament_fit as fit
from experiments.cale import pivot_ribbon as p
from experiments.cale import pivot_strand_gpu as s
from experiments.cale.causal_stats import check


def project(x, d):
    core = d.reshape(4, -1).clone()
    core[1::2] = 0
    core = core.flatten()
    side = d - core
    y = s.peer(x)
    delta = y.double() - x.double()

    def component(v):
        u = v / v.norm()
        return (delta @ u)[:, None] * u

    a, b = component(core), component(side)
    shifts = {"core": a, "side": b, "both": a + b, "axis": component(d)}
    check(
        not a.reshape(len(x), 4, -1)[:, 1::2].any()
        and not b.reshape(len(x), 4, -1)[:, ::2].any(),
        "disjoint support",
    )
    arms = {p.NATIVE: x, p.FULL: y}
    energies = {"total": delta.square().sum(1).tolist()}
    for k, v in shifts.items():
        before = (x.double() + v).to(x.dtype)
        after = (y.double() - v).to(y.dtype)
        check(
            s.peer(before).equal(after) and ((delta - v) * v).sum(1).abs().max() < 1e-7,
            "projection",
        )
        arms[k] = before
        arms[k + "_rest"] = after
        energies[k] = v.square().sum(1).tolist()
    turns = {}
    for k in p.CONTROLS:
        backward = k.endswith("_back")
        src, tgt = (y, arms[k[:-5] + "_rest"]) if backward else (x, arms[k])
        variants, turns[k] = s.rotate(src, tgt)
        arms.update({k + "." + sign: t for sign, t in variants.items()})
    return arms, {"turns": turns, "energy": energies, "digest": p.CALIBRATION}


def data():
    d = fit.read(p.ROOT)
    check(d["digest"] == p.CALIBRATION, "frozen directions")
    return d["vectors"]


def run(dest, packed, source, folder, job):
    vectors = data()

    def operate(layer, slots):
        def build(x, ids, i):
            panel = p.PANELS[i // 8]
            return project(
                x, torch.tensor(vectors[panel], device=x.device, dtype=torch.float64)
            )

        for i, t in enumerate(slots):
            s.early(layer, t, i, p, build)

    s.base.execute(p, dest, packed, source, job, "ribbon", 418, "lattice", operate)


if __name__ == "__main__":
    run(**vars(s.g.cli.cli().parse_args()))
