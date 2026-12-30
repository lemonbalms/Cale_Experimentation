"""Signed pathway tests with fixed readout backgrounds and joint nulls."""

import itertools
from math import factorial

import numpy as np

from experiments.cale import pivot_alder_factor as prior
from experiments.cale import pivot_larch as p
from experiments.cale import pivot_larch_data as data
from experiments.cale import pivot_oak_report as oak
from experiments.cale.causal_stats import check


def shares(grid, bits):
    n = len(bits)
    check(len(grid) == 2**n, "factorial support")
    parts = {}
    for name, bit in bits.items():
        total = np.zeros_like(grid[0])
        for mask, y in enumerate(grid):
            if mask & bit:
                continue
            s = mask.bit_count()
            total += (grid[mask | bit] - y) * factorial(s) * factorial(n - 1 - s)
        parts[name] = total
    check(
        np.array_equal(sum(parts.values()), factorial(n) * (grid[-1] - grid[0])),
        "permutation sum",
    )
    return parts


def effects(y, clamp, live):
    # All entries are C(original)-C(edited). Compare identical downstream inputs.
    u = {name: y[:, :, i, :] for i, name in enumerate(data.NAMES)}
    base = u["z0.m0"]
    out = {
        "carry": u["z3.m15"] - base,
        "skip0": u["z3.m0"] - base,
        "skip3": u["z3.m15"] - u["z0.m15"],
        "clamp": clamp - base,
        "live": live - base,
        "through404": live - clamp,
    }
    scales = {}
    for q in (1, 2):
        out[f"actual{q}"] = u[f"z{q}.m{q * 5}"] - base
        out[f"skip{q}"] = u[f"z{q}.m0"] - base
    for z in (0, 3):
        grid = [u[f"z{z}.m{m}"] for m in range(16)]
        x, d, a, h = grid[::5]
        fields = {
            "total": h - x,
            "direct.alone": d - x,
            "direct.last": h - a,
            "attention.alone": a - x,
            "attention.last": h - d,
            "interaction": h - a - d + x,
            "direct.attention": d - a,
            "value.alone": grid[3] - x,
            "value.last": h - grid[12],
            "gain.alone": grid[12] - x,
            "gain.last": h - grid[3],
            "value.gain": grid[3] - grid[12],
        }
        for name, v in fields.items():
            out[f"z{z}.{name}"] = v
        for name, v in shares(grid, p.BITS).items():
            key = f"z{z}.share.{name}"
            out[key] = v
            scales[key] = 24
    single = {}
    for z, q in p.ROUTES:
        prefix = f"z{z}.q{q}"
        cells = [
            u[f"z{z}.m{4 * z}"],
            *(u[f"{prefix}.e{i}"] for i in range(1, 7)),
            u[f"z{z}.m{4 * z + q}"],
        ]
        phi = shares(cells, p.EXPERT)
        for name, bit in p.EXPERT.items():
            single[prefix + "." + name] = {
                "first": oak.mean(cells[bit] - cells[0]),
                "last": oak.mean(cells[7] - cells[7 - bit]),
            }
        for a, b in itertools.combinations(p.EXPERT, 2):
            phi[a + "." + b] = phi[a] - phi[b]
        for name, v in phi.items():
            key = prefix + "." + name
            out[key] = v
            scales[key] = 6
    rotations = {name: u[name] - base for name in p.NULLS}
    check(
        len(out) == 66
        and np.array_equal(out["carry"], out["skip0"] + out["z3.total"])
        and np.array_equal(out["carry"], out["skip3"] + out["z0.total"]),
        "fixed output bases",
    )
    return out, scales, rotations, single


def sign(x):
    check(x.shape == (96,) and np.isfinite(x).all(), "one vote per stem")
    yes, no = int((x > 0).sum()), int((x < 0).sum())
    prob = prior.tail(yes, no)
    blocks = np.sign(x).astype(int).reshape(4, 24).sum(1).tolist()
    return {
        "for": yes,
        "against": no,
        "p": prob,
        "blocks": blocks,
        "pass": min(blocks) > 0 and prob < 0.025 / p.FAMILY,
    }


def evaluate(frame, k, valid):
    def extract(key):
        # Upstream rotations require only the primary row, also in the Oak bank.
        def loss(q):
            return np.stack(
                [
                    oak.loss(frame, key, q, edit)
                    for edit in (p.EDITS if key == k else p.EDITS[:1])
                ],
                axis=-1,
            )

        score = prior.impact(frame["edges"][key]["scores"])
        if key != k:
            score = score[..., :1]
        return effects(score, loss("drop"), loss("live"))

    info = frame["edges"][k]
    rows, scales, rotations, single = extract(k)
    plus, minus = (extract(k + "." + q)[0] for q in ("plus", "minus"))
    tests, verdict, estimates = {}, {}, {}
    for name, y in rows.items():
        cols = [
            y[..., 0],
            y[..., 1],
            y[..., 2],
            plus[name][..., 0],
            minus[name][..., 0],
        ]
        estimates[name] = oak.mean(np.stack(cols, axis=2) / scales.get(name, 1))
        v = cols[0][:, 1]
        controls = {
            "zero": 0,
            "row.plus": cols[1][:, 1],
            "row.minus": cols[2][:, 1],
            "up.plus": cols[3][:, 1],
            "up.minus": cols[4][:, 1],
        }
        verdict[name] = {}
        for direction, factor in (("positive", 1), ("negative", -1)):
            items = []
            for key, ctrl in controls.items():
                rec = sign(v * factor - abs(ctrl))
                tests[f"{name}.{direction}.{key}"] = rec
                items.append(rec["pass"])
            verdict[name][direction] = valid and all(items)
    for q, name in enumerate(("z0.direct.alone", "z0.attention.alone", "z0.total"), 1):
        for direction, factor in (("positive", 1), ("negative", -1)):
            ok = info["controls"][str(q)]["group"]["matched"]
            for side in ("plus", "minus"):
                rec = sign(
                    factor * rows[name][:, 1, 0]
                    - abs(rotations[f"q{q}.{side}"][:, 1, 0])
                )
                tests[f"{name}.{direction}.down.{side}"] = rec
                ok = ok and rec["pass"]
            verdict[name]["down." + direction] = (
                valid and ok and tests[f"{name}.{direction}.zero"]["pass"]
            )
    check(len(tests) == 672, "full family per frame")
    return {
        "valid": valid,
        "estimates": estimates,
        "verdict": verdict,
        "tests": tests,
        "single": single,
        "routes": info["routes"],
        "control_geometry": info["controls"],
        "rotations": {name: oak.mean(v) for name, v in rotations.items()},
        "grid": prior.summary(frame, info["scores"]),
        "clamp": oak.summarize(frame, frame["data"][k]["drop"]),
        "live": oak.summarize(frame, frame["data"][k]["live"]),
    }
