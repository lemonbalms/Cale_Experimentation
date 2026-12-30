"""Verify the frozen model, every conditional control and the full output inventory."""

from types import SimpleNamespace

import numpy as np

from experiments.cale import pivot_pecan_data as old
from experiments.cale import pivot_sorrel as p
from experiments.cale.causal_stats import check

prior = old.prior
TOKENS = [
    "df78c4c0c84a11d29e8820e92e3c1d2e7d4c90473b9d0bbf36255bff753e99b9",
    "af23436d581a7a81bff6c7d3acc886a1cf6183500355c381f091bacf21ee17fe",
    "6181dfe0adc56cdca5f8361f355b94ee78818d4219fbd8f72ed8ed6a322675cc",
]
BASIC = tuple(f"{k}{d}" for k in p.ROLES for d in p.CHANGES)
TRACE = tuple(f"{k}.{step}" for k in p.DEPTH for step in p.STEPS)
PARAM = tuple(
    f"{axis}.{tag}" for axis in p.AXES for tag in (*p.STATES, "netP", "netPT")
)


def edges(h):
    return BASIC + TRACE if h in p.TRACED else BASIC


def keys(h):
    return {
        *p.STATES,
        "write",
        "joint",
        *("grid" + k for k in p.GRID if int(k[0]) == h),
        *(k + ".start" for k in BASIC),
        *(k + "." + v for k in edges(h) for v in p.VARIANTS),
        *(f"{a}.{v}.{k}" for a in p.AXES for v in p.VARIANTS for k in p.STATES),
    }


def validate(r, i):
    check(
        set(r)
        == {
            "axis",
            "matrices",
            "down",
            "restored",
            "native",
            "rival",
            "routes",
            "scores",
        }
        and all(r[k] == v for k, v in prior.prev.prior.FROZEN.items())
        and r["down"] == prior.prev.ORIGINAL["down"]
        and tuple(r["scores"]) == p.ARMS
        and set(r["routes"]) == {"cross"},
        "same model",
    )
    for v in r["scores"].values():
        prior.turns.base.r.screen.validate(v)
    cross = r["routes"]["cross"]
    h = i % 8 // 2
    scores = cross["scores"]
    check(
        set(cross) == {"scores", "controls", "streams", "readers"}
        and not cross["controls"]
        and set(scores) == keys(h)
        and set(cross["streams"]) == set(edges(h))
        and set(cross["readers"]) == set(p.AXES),
        "complete crossed contrasts",
    )
    for name, d in cross["streams"].items():
        g = prior.turns.validate_gram(d, (2, 4))
        held = {"P": [1, 3], "T": [0, 1, 2], "absolute": [1]}.get(name[:-1])
        if held:
            check(not g[:, held].any(), "unchanged streams")
    for detail in cross["readers"].values():
        prior.turns.validate_gram(detail["gram"], ())
        check(
            all(
                np.isfinite(detail[k])
                for k in ("before", "after", "other_before", "other_after")
            ),
            "finite projections",
        )
    for key in BASIC:
        origin = f"grid{h}33" if key[:-1] in ("fixed", "absolute") else "PT"
        if not key.startswith("background"):
            check(scores[key + ".start"] == scores[origin], "fixed origin")
    check(scores[f"grid{h}{h}{h}"] == scores["PT"], "local replication")
    if h in p.TRACED:
        for v in p.VARIANTS:
            check(
                scores["prefix.0a." + v] == scores["single.0a." + v],
                "initial contribution",
            )
        check(
            scores["prefix.39m.actual"] == scores["fixed3.actual"],
            "recomposed terminal",
        )


def reciprocal(jobs):
    # The frozen rival token is host-specific. Compare the other nine entries.
    for job in jobs:

        def row(i, job=job):
            return job[i]["routes"]["cross"]["scores"]

        for i in range(32):
            h = i % 8 // 2
            for d in p.CHANGES:
                g = h ^ d
                other = row(i ^ (2 * d))
                for name, expected in {
                    "host": other[f"grid{g}{h}{h}"],
                    "P": row(i)[f"grid{h}{g}{h}"],
                    "T": row(i)[f"grid{h}{h}{g}"],
                    "fixed": other[f"grid{g}33"],
                    "all": other["PT"],
                    "background": other[f"background{d}.start"],
                }.items():
                    check(
                        np.array_equal(
                            np.array(row(i)[f"{name}{d}.actual"])[:, :9],
                            np.array(expected)[:, :9],
                        ),
                        "crossed endpoints",
                    )
                if g == 3:
                    check(
                        row(i)[f"absolute{d}.actual"] == row(i)[f"background{d}.start"],
                        "fixed 023",
                    )
                if h == 3:
                    check(
                        row(i)[f"background{d}.start"] == row(i)["PT"],
                        "fixed background",
                    )


def load(root):
    adapter = SimpleNamespace(
        PRIOR=p.PRIOR,
        NATIVE=p.NATIVE,
        pairs=p.pairs,
        spec=p.spec,
        columns=lambda i: [],
    )
    jobs, meta = prior.load(
        root, plan=adapter, key="sorrel", number=541, validator=validate, tokens=TOKENS
    )
    reciprocal(jobs)
    del meta["columns"]
    readers = {}
    for i, pair in [(0, "AC"), (16, "BD")]:
        value = jobs[0][i]["routes"]["cross"]["readers"]
        check(
            all(
                row["routes"]["cross"]["readers"] == value
                for job in jobs
                for row in job[i : i + 16]
            ),
            "constant reader",
        )
        readers[pair] = value
    return jobs, {**meta, "readers": readers}


def dose(raw):
    g = np.asarray(raw, dtype=float)
    check(g.shape == (3, 2, 4, 3, 3), "three workers by two endings")
    total = g.sum(2)
    moving = g[np.any(g != 0, axis=(-1, -2))]
    units = np.concatenate((total.reshape(6, 3, 3), moving))
    norm = np.sqrt(np.diagonal(units, axis1=-2, axis2=-1))
    valid = (norm > 0).all(1)
    if not valid.all():
        return {"matched": False, "zero": int((~valid).sum())}
    ratios = norm[:, 1:] / norm[:, :1]
    cos = abs(units[:, 0, 1:] / (norm[:, :1] * norm[:, 1:]))
    lo, hi, c = map(float, (ratios.min(), ratios.max(), cos.max()))
    return {
        "matched": lo >= 0.95 and hi <= 1.05 and c <= 0.05,
        "low": lo,
        "high": hi,
        "cos": c,
    }


def frame(jobs, i):
    panel = p.PANELS[i // 8]
    h = i % 8 // 2
    truth, base = prior.context(jobs, i, "cross", plan=p, edges=())
    geo = {
        k: dose([job[i]["routes"]["cross"]["streams"][k] for job in jobs])
        for k in edges(h)
    }
    sides = [{}, {}]
    for k in sorted(keys(h)):
        raw = prior.read(jobs, i, "routes", "cross", "scores", k, plan=p)
        for j, c in enumerate(panel[:2]):
            sides[j][k] = old.measure(raw[:, j], truth[:, j], ord(c) - 33)
    return base["baseline"], geo, sides
