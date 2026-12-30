"""Audit model, prompt, BF16, geometry, order and frozen competitors together."""

import numpy as np

from experiments.cale import pivot_lime as p
from experiments.cale import pivot_plum_data as prior
from experiments.cale.causal_stats import check
from experiments.cale.pivot_beech_data import bf16

TOKENS = [
    "355eefd29557ec74426dbfa61a241a8523085118f8da85bb8c6f579f44685c1d",
    "2a1ef4694c04fedc44c120d5c4287f9502675ee82b766a933bf16e699883f1d8",
    "792a8d8d688db35ad398eaf3ce1d52ba00a3b60b03bf16a7b166ec5040a93a07",
]
NAMES = ("host", "switch", *p.EDGES[1:])


def silu(x):
    return x / (1 + np.exp(-x))


def terms(grid):
    """Rebuild cross terms by six ordered products, independently of GPU sums."""
    a, b, prod = np.moveaxis(grid, -1, 0)
    s = silu(a)
    out = {}
    cells = {m: prod[..., j, :] for j, m in enumerate(p.MASKS)}
    triple = sum((-1) ** (3 - m.bit_count()) * v for m, v in cells.items())
    for origin, order in p.ORIGINS.items():

        def parse(x, order=order):
            z = x[..., [p.MASKS.index(k) for k in order], :]
            changes = z[..., 1:4, :] - z[..., 0:1, :]
            return z[..., -1, :], z[..., 0, :] + changes.sum(-2), changes

        _, A, _ = parse(a)
        joint, B, db = parse(b)
        gate, S, ds = parse(s)
        final, linear, _ = parse(prod)
        residual, estimate, _ = parse(prod - s * b)
        parts = {
            "upstream": gate * joint - silu(A) * B,
            "curve": (silu(A) - S) * B,
            "cross": sum(
                ds[..., j, :] * db[..., k, :]
                for j in range(3)
                for k in range(3)
                if j != k
            ),
            "roundoff": residual - estimate,
        }
        check(
            np.allclose(sum(parts.values()), final - linear, atol=1e-10, rtol=1e-12),
            "closure",
        )
        out[origin] = {**parts, "total": final - linear}
    check(
        np.allclose(
            out["native"]["total"] - out["switch"]["total"], triple, atol=1e-10, rtol=0
        ),
        "three-stream inclusion-exclusion",
    )
    return out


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
            "vertices",
        }
        and all(row[k] == v for k, v in prior.prev.prior.FROZEN.items())
        and row["down"] == prior.prev.ORIGINAL["down"]
        and tuple(row["scores"]) == p.ARMS
        and set(row["routes"]) == set(p.GROUPS),
        "frame inventory",
    )
    for v in row["scores"].values():
        prior.turns.base.r.screen.validate(v)
    grid = prior.numbers(row["vertices"], (64, 8, 8, 3))
    a, b, mid = np.moveaxis(grid, -1, 0)
    check(
        np.array_equal(grid, bf16(grid))
        and np.allclose(mid, silu(a) * b, rtol=0.008, atol=1e-30),
        "BF16 inputs and product",
    )
    rebuilt = terms(grid)
    for group, panel in row["routes"].items():
        check(
            set(panel) == {"scores", "controls"}
            and set(panel["scores"]) == set(NAMES)
            and set(panel["controls"]) == set(p.EDGES),
            "edit inventory",
        )
        for k, v in panel["controls"].items():
            check(set(v) == {"gram", *p.NULLS}, "rotation inventory")
            gram = prior.turns.validate_gram(v["gram"], (64,))
            start = "host" if k.startswith("native_") else "switch"
            stop = "host" if k == "restore" else k
            raw = panel["scores"]
            zero = gram[:, 0, 0] == 0
            check(
                np.array_equal(
                    np.asarray(raw[start])[zero], np.asarray(raw[stop])[zero]
                ),
                "unchanged state",
            )
            # Summed BF16 singles and the original switch need no sigmoid approximation.
            if k in ("restore", "native_total", "switch_total"):
                v0 = mid[:, 0 if start == "host" else -1]
                v1 = (
                    mid[:, 0]
                    if k == "restore"
                    else bf16(v0 - rebuilt[k.split("_")[0]]["total"])
                )
                same = (v0 == v1)[:, p.members(group)].all(-1)
                check(zero[same].all(), "rounded no-op")


def load(root=p.ROOT):
    return prior.load(
        root, plan=p, key="lime", number=501, validator=validate, tokens=TOKENS
    )


def read(jobs, i, *keys):
    return prior.read(jobs, i, *keys, plan=p)


def context(jobs, i, group):
    return prior.context(jobs, i, group, plan=p, edges=p.EDGES)
