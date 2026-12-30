"""Verify held-out magnitudes, fixed parameter geometry, and every raw decision."""

import hashlib

import numpy as np

from experiments.cale import pivot_agate_report as fit
from experiments.cale import pivot_lyra as p
from experiments.cale import pivot_parallax_data as d
from experiments.cale.causal_stats import check

PATHS = {"live": "core", "held": "core.7"}
BASE = (p.NATIVE, "core.7", "core")


def validate(row, i):
    check(
        set(row)
        == {
            "scores",
            "held",
            "turns",
            "step",
            "match",
            "coefficient",
            "geometry",
            "reader",
            "fit",
            "restored",
        }
        and row["restored"] == p.ref.prior.HEAD,
        "structure and restoration",
    )
    d.validate_scores(row, p, p.HELD, BASE)
    for k in ("step", "match"):
        d.s.r.base.r.numbers(row[k], (64,))


def geometry(stats):
    check(tuple(stats) == p.TREATMENTS, "reader inventory")
    out = {}
    for name, x in stats.items():
        key, scale = name.split(".")
        radius = fit.RADIUS * int(scale)
        check(radius == x["radius"], "fixed radius")
        g = d.s.r.validate_gram(x["gram"], ())
        row = d.s.r.base.r.numbers(x["row_norms"], (3, 2), nonnegative=True)
        leak = d.s.r.base.r.numbers(x["leak"], (3,), nonnegative=True)
        check(
            np.allclose((row * row).sum(1), g.diagonal(), atol=1e-11, rtol=0), "row sum"
        )
        r = d.s.r.dose(g)
        errors = float(abs(row / radius - 1).max())
        ok = (
            r["matched"]
            and errors <= 0.05
            and (key == "original_axis" or max(leak) <= 0.05)
        )
        check(
            len(set(x["digests"])) == 3
            and all(d.s.r.base.r.digest(v) for v in x["digests"]),
            "fixed row identifiers",
        )
        out[name] = {
            **r,
            "radius_error": errors,
            "max_leak": float(leak.max()),
            "usable": bool(ok),
        }
    return out


def length(x, y):
    check(
        np.allclose(x["step"], x["coeff"][:, ::-1] - x["coeff"], atol=1e-9, rtol=0),
        "projection",
    )
    check(np.array_equal(x["match"], np.sign(x["step"]) * abs(y["step"])), "partner")

    def diagnose(a, b):
        ratios = np.divide(a, b, out=np.zeros_like(a), where=b > 0)
        return {
            "misses": int((abs(ratios - 1) > 0.05).sum()),
            "max_error": float(abs(ratios - 1).max()),
        }

    a, b = x["norms"]["match"], y["norms"]["core"]

    def pooled(v):
        return np.sqrt((v.reshape(32, 3, 2) ** 2).sum(0))

    group = diagnose(pooled(a), pooled(b))
    return {
        "group": group,
        "individual": diagnose(a, b),
        "nominal": abs(x["step"]).mean(0).tolist(),
        "matched": abs(x["match"]).mean(0).tolist(),
        "ok": bool(group["misses"] == 0 and (a > 0).all() and (b > 0).all()),
    }


def load(root):
    jobs, meta = d.intake.load(root, p, "lyra", 424, validate)
    name = "pivot-agate.json"
    fixed = d.intake.preflight.read(root / name)
    check(fixed == fit.main(root), "recomputed calibration")
    meta["hashes"][name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
    stats = jobs[0][0]["geometry"]
    check(
        all(
            v["geometry"] == stats and v["fit"] == meta["hashes"][name]
            for job in jobs
            for v in job
        ),
        "no adaptation",
    )
    new = [d.align(jobs, i, p, p.HELD, displacements=True) for i in range(24)]
    for i, x in enumerate(new):
        x["length"] = length(x, new[p.partner(i)])
    return new, {
        **meta,
        "spec": p.spec(),
        "doses": geometry(stats),
        "parameters": stats,
    }


def reader(frame, k):
    return d.read(frame, k, "raw", p.STATES, BASE)
