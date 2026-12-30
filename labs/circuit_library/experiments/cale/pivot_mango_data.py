"""Verify token and weight identity, both endpoints, casts and every transported delta."""

import numpy as np

from experiments.cale import pivot_mango as p
from experiments.cale import pivot_pear_data as pear
from experiments.cale import pivot_plum_data as prior
from experiments.cale.causal_stats import check
from experiments.cale.pivot_beech_data import bf16

TOKENS = [
    "c243bcd815f8716753f1f8cc852ceec591118fca9df00aa603b6fe1f1c10abcd",
    "0b80183dcc121c4ace1ab3315cd6cb97ae3b986ffc62016197cf368c396b6176",
    "6289f3237fbd856af369d044478a8b68c8572580c54c55510362caf7f2b4e825",
]
READERS = pear.READERS
NAMES = {
    "host",
    *(k + "_" + s for k in p.MATRICES for s in ("source", "live", "frozen")),
}
SHAPES = {
    "cube": (16, 2, 2),
    "delta": (2,),
    "round": (2,),
    "exact": (2, 2),
    "live_head": (2,),
}


def verify_run(run, start, finish, zero):
    check(set(run) == set(SHAPES), "precision records")
    z = {k: prior.numbers(run[k], (64, *shape)) for k, shape in SHAPES.items()}
    cube = z["cube"]
    check(
        np.array_equal(cube[:, 0, 0], start) and np.array_equal(cube[:, 0, 1], finish),
        "vocabulary read",
    )
    check(np.array_equal(cube[:, :8], bf16(cube[:, :8])), "native dtype")
    check(
        np.array_equal(cube[zero, :, 0], cube[zero, :, 1])
        and not z["delta"][zero].any(),
        "unchanged product",
    )
    check(
        np.allclose(
            cube[:, 15, 1] - cube[:, 15, 0], z["delta"], rtol=1e-10, atol=1e-10
        ),
        "transport",
    )
    check(np.array_equal(bf16(cube[:, 8]), z["exact"]), "cast endpoints")
    check(np.array_equal(bf16(cube[:, 8, 0] + z["delta"]), z["round"]), "blind cast")


def validate_route(r, g):
    check(
        set(r) == {"runs", "weights", "scores", "controls", "step"}
        and not r["controls"]
        and set(r["scores"]) == NAMES
        and set(r["runs"]) == set(p.MATRICES)
        and set(r["weights"]) == {"raw", "static"},
        "matrix coverage",
    )
    check(r["scores"]["host"] == r["scores"]["original_live"], "host")
    step = prior.numbers(r["step"], (64,))
    j = int(p.CHANNELS[g][2] == "db")
    for k in p.MATRICES:
        a, b = [
            prior.numbers(r["scores"][k + "_" + t], (64, 10))[:, [j, j + 2]]
            for t in ("source", "frozen")
        ]
        verify_run(r["runs"][k], a, b, step == 0)
    for z in r["weights"].values():
        check(pear.weight(z)["valid"], "column geometry")


def validate(row, i):
    check(
        set(row)
        == {
            "axis",
            "matrices",
            "down",
            "restored",
            "native",
            "rival",
            "routes",
            "scores",
            "readers",
        }
        and row["readers"] == READERS
        and all(row[k] == v for k, v in prior.prev.prior.FROZEN.items())
        and row["down"] == prior.prev.ORIGINAL["down"]
        and tuple(row["scores"]) == p.ARMS
        and set(row["routes"]) == set(p.CHANNELS),
        "frame inventory",
    )
    for v in row["scores"].values():
        prior.turns.base.r.screen.validate(v)
    for g, r in row["routes"].items():
        validate_route(r, g)


def load(root):
    jobs, meta = prior.load(
        root, plan=p, key="mango", number=513, validator=validate, tokens=TOKENS
    )
    geometry = {}
    for g in p.CHANNELS:
        sample = jobs[0][0]["routes"][g]["weights"]
        check(
            all(row["routes"][g]["weights"] == sample for job in jobs for row in job),
            "column stability",
        )
        geometry[g] = {k: pear.weight(z) for k, z in sample.items()}
    return jobs, {**meta, "readers": READERS, "geometry": geometry}


def read(jobs, i, *path):
    return prior.read(jobs, i, *path, plan=p)


def context(jobs, i, g):
    return prior.context(jobs, i, g, plan=p, edges=())
