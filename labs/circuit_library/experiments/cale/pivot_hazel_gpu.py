"""Dissect the shared write at fixed native and perturbed operands of MLP38."""

from contextlib import contextmanager
from unittest.mock import patch

import torch

from experiments.cale import (
    pack_model,
    preflight,
)
from experiments.cale import pivot_hazel as p
from experiments.cale import pivot_spruce_gpu as s
from experiments.cale.causal_stats import check

g, w = s.g, s.w


def replace(x, y, idx):
    z = x.clone()
    z[:, idx] = y[:, idx]
    return z


@contextmanager
def ablate(proj, source, idx):
    with torch.no_grad():
        check(proj.weight.equal(source), "clean down matrix")
        try:
            proj.weight[:, idx] = 0
            check(not proj.weight[:, idx].count_nonzero(), "columns zero")
            yield
        finally:
            proj.weight.copy_(source)
        check(proj.weight.equal(source), "undo columns")


def states_and_controls(layer, t, i, vectors):
    saved = {}
    movement = s.prev.movement

    def observe(*args):
        arms, record = movement(*args)
        saved.update(record)
        return arms, record

    with patch.object(s.prev, "movement", observe):
        states = s.capture(layer, t, i, vectors)
    t["record"].update(saved)
    t["record"]["rotations"] = {}
    return states


def interventions(proj, a, b, key, groups):
    both = s.inject(b, a["shared"], a["gate"])
    cells = {
        "15": s.inject(b, b["shared"]),
        "0": b["res"] + w.product(a["total"], a["gain"]),
        "value": s.inject(b, a["shared"]),
        "gate": s.inject(b, b["shared"], a["gate"]),
        "both": both,
    }

    def write(z):
        return s.inject(b, s.project(proj, z))

    for label, x, y in (("drop", b, a), ("keep", a, b)):
        for tag, idx in groups.items():
            cells[label + tag] = write(replace(x["mid"], y["mid"], idx))
    rotations = {}
    if key in p.LEVELS:
        for name in p.ROTATE:
            rot, rotations[name] = g.s.rotate(cells["15"], cells[name])
            cells.update({name + "." + side: v for side, v in rot.items()})
        for size in ("32", "1"):
            for branch in ("act", "up"):
                other = "act" if branch == "up" else "up"
                cells[branch + size] = write(
                    replace(b[branch], a[branch], groups["T" + size]) * b[other]
                )
        t, m = groups["T1"][0], groups["M1"][0]
        scale = proj.weight[:, t].double().norm() / proj.weight[:, m].double().norm()
        shift = (a["mid"][:, t].double() - b["mid"][:, t].double()) * scale
        for side, sign in (("plus", 1), ("minus", -1)):
            z = b["mid"].clone()
            z[:, m] = (z[:, m].double() + sign * shift).to(z.dtype)
            cells["scaled." + side] = write(z)
        shifts = torch.stack(
            [
                cells[name].double() - cells["15"].double()
                for name in ("dropT1", "scaled.plus", "scaled.minus")
            ],
            1,
        )
        rotations["scaled"] = (shifts @ shifts.transpose(1, 2)).tolist()
    return {k: v.cpu() for k, v in cells.items()}, rotations


def weight_experiments(proj, source, states, bank, groups):
    for tag, idx in groups.items():
        expected = {}
        for key in (p.NATIVE, *p.LEVELS):
            z = states[key]["mid"].clone()
            z[:, idx] = 0
            expected[key] = s.project(proj, z)
        with ablate(proj, source, idx):
            for key, control in expected.items():
                b = states[key]
                actual = s.project(proj, b["mid"])
                check(actual.equal(control), "column vs product zero")
                bank[key]["zero" + tag] = s.inject(b, actual).cpu()
        for key in expected:
            b = states[key]
            y = s.project(proj, b["mid"])
            check(
                y.equal(b["shared"]) and s.inject(b, y).cpu().equal(bank[key]["15"]),
                "projection recovery",
            )


def run(dest, packed, source, folder, job):
    vectors = g.iris.r.data()
    hashes, groups = p.selection(p.ROOT)

    def operate(layer, slots):
        check(s.verify(layer, source) == hashes, "calibration matrices")
        proj = layer.mlp.shared_expert.down_proj
        index = preflight.check_index(
            preflight.read(source / "model.safetensors.index.json")
        )
        original = pack_model.tensor(
            source, index, f"{preflight.PREFIX}38.mlp.shared_expert.down_proj.weight"
        ).to(proj.weight.device, copy=True)
        for i, t in enumerate(slots):
            states = states_and_controls(layer, t, i, vectors)
            a = states[p.NATIVE]
            bank = {p.NATIVE: {"15": s.inject(a, a["shared"]).cpu()}}
            for key in p.SOURCES:
                bank[key], rot = interventions(proj, a, states[key], key, groups)
                if rot:
                    t["record"]["rotations"][key] = rot
            weight_experiments(proj, original, states, bank, groups)
            check(
                all(
                    tuple(cells) == p.arms(key) and cells["15"].equal(t["tails"][key])
                    for key, cells in bank.items()
                ),
                "complete replay",
            )
            t["cross"] = bank
            t["record"].update(
                calibration=p.CALIBRATION,
                restored=g.iris.m.g.edit.digest(proj.weight.cpu()),
            )
        check(s.verify(layer, source) == hashes, "restored checkpoint")

    with (
        patch.object(g.base.fold, "Fold", g.PrefixFold),
        patch.object(w.prior, "late", s.prev.late),
    ):
        g.base.execute(p, dest, packed, source, job, "hazel", 437, "lattice", operate)


if __name__ == "__main__":
    run(**vars(g.iris.g.cli.cli().parse_args()))
