"""Reconstruct signed projection components and check both pilot wordings."""

import json

import numpy as np

from experiments.cale import pivot_corners as p
from experiments.cale import pivot_splithead_report as ref
from experiments.cale import preflight
from experiments.cale.causal_stats import check

r = ref.r


def bf16(a):
    """Nearest-even multiplication rounding from exact products of BF16 factors."""
    b = np.asarray(a, dtype=np.float32).view(np.uint32)
    check(np.isfinite(b.view(np.float32)).all(), "finite products")
    u = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return u.view(np.float32).astype(np.float64)


def corners(inputs):
    g, u, h, v = inputs.T
    return {
        "original": bf16(g * u),
        "gate": bf16(h * u),
        "up": bf16(g * v),
        "both": bf16(h * v),
    }


def validate(records, row):
    check(set(records) == set(p.SOURCES), "factor sources")
    native = None
    for key, rec in records.items():
        item = row["arms"][key]
        check(set(rec) == {"factors", *ref.MIRRORS}, "factorial coverage")
        inputs = r.numbers(rec["factors"], (64, 4))
        check(np.array_equal(inputs, bf16(inputs)), "BF16 factors")
        c = corners(inputs)
        start = np.column_stack((inputs[:, :2], c["original"])).astype(np.float32)
        changed = np.column_stack((inputs[:, 2:], c["both"])).astype(np.float32)
        if native is None:
            native = start
        check(np.array_equal(native, start), "recipient identity")
        d = start[np.arange(64) ^ 1] - start
        e = changed - start
        check(
            np.array_equal(
                np.stack([d * d, d * e, e * e], axis=-1), np.asarray(item["response"])
            ),
            "signed moments",
        )
        for label in ref.MIRRORS:
            mode, part = label.split(".")
            a = r.numbers(rec[label], (64, 8))
            before, after = a[:, :2].T
            base, target = (
                ("original", part)
                if mode == "insert"
                else ("both", {"gate": "up", "up": "gate", "both": "original"}[part])
            )
            check(
                np.array_equal(before, c[base]) and np.array_equal(after, c[target]),
                "corner mismatch",
            )
            for at in (2, 5):
                inner, norm, energy = a[:, at : at + 3].T
                check(
                    (norm >= 0).all()
                    and (energy >= 0).all()
                    and (inner**2 <= norm * energy * (1 + 1e-10)).all()
                    and not energy[before == after].any(),
                    "column geometry",
                )
            # reflect subtracts in FP32 before the FP64 norm. The signed axis
            # subtracts in FP64. Bound the squared-norm discrepancy by FP32 error.
            check(
                np.allclose(
                    a[:, 4],
                    np.array(item["mirror"][label])[:, 0],
                    atol=0,
                    rtol=2 * np.finfo(np.float32).eps,
                ),
                "score displacement",
            )
            check((a[:, 3] > 0).all() and (a[:, 3] == a[0, 3]).all(), "fixed column")
            check(
                np.array_equal(a[:, [3, 6]], np.array(rec[mode + ".both"])[:, [3, 6]]),
                "fixed axis",
            )


def pilot(jobs):
    cells = {}
    for index, label in enumerate(p.LABELS):
        scores = [job[index + 6] for job in jobs]
        for score in scores:
            r.screen.validate(score)
        for i, panel in enumerate(p.PANELS):
            result = {}
            for letter in panel:
                gaps = []
                for at, pair in enumerate(p.sets()[i][: p.N]):
                    side = next(j for j, x in enumerate(pair) if x[-1] == letter)
                    word = pair[side]
                    n = 32 * i + 2 * (at // 3) + side
                    check(p.pilot(at % 3)[n] == word, "recipient")
                    answer = word[0 if label.endswith("first") else -1]
                    v = scores[at % 3]
                    gap = (
                        v["letters"][n][ord(answer) - 65]
                        - v["values"][n][int(v["top"][n][0] == ord(answer) - 33)]
                    )
                    gaps.append(gap)
                a = np.array(gaps).reshape(2, 24)
                wins = (a > 0).sum(1)
                result[letter] = {
                    "wins": int(wins.sum()),
                    "blocks": wins.tolist(),
                    "leads": a.mean(1).tolist(),
                    "eligible": bool(
                        wins.sum() >= 42 and wins.min() >= 19 and a.mean(1).min() > 0
                    ),
                }
            cells[panel + "." + label] = result
    return {
        "cells": cells,
        "eligible": all(
            item["eligible"] for c in cells.values() for item in c.values()
        ),
    }


def decompose(x, peer):
    """Use the identical donor reference in insert and repair."""
    g, u, h, v = x.T
    a, b = peer[:, :2].T
    d = bf16(a * b) - bf16(g * u)
    exact = a * b - g * u
    parts = {"gate": u * (h - g), "up": g * (v - u), "interaction": (h - g) * (v - u)}
    e = bf16(h * v) - bf16(g * u)
    parts["rounding"] = e - (h * v - g * u)
    check(
        np.allclose(sum(parts.values()), e, rtol=1e-11, atol=1e-14), "product identity"
    )
    terms = {k: q * d for k, q in parts.items()}
    terms.update(
        total=d * e,
        unrounded=exact * (h * v - g * u),
        reference=d * d,
        exact_reference=exact * exact,
    )
    return terms


def signed(a):
    return {
        "positive": int((a > 0).sum()),
        "zero": int((a == 0).sum()),
        "negative": int((a < 0).sum()),
    }


def ratio(num, den):
    check(float(den.sum()) > 0, "positive energy")
    return float(num.sum() / den.sum())


def project(q, at):
    inner, norm, energy = q[:, at : at + 3].T
    z = np.divide(inner, norm, out=np.zeros_like(inner), where=norm > 0)
    check(not inner[norm == 0].any(), "zero axis")
    return z, energy


def collect(jobs, words, index):
    def col(k, field):
        a = np.array([job[index]["trace"][k][field] for job in jobs])
        v = a.reshape(3, 32, 2, -1).transpose(1, 0, 2, 3).reshape(96, 2, -1)
        flip = [x[-1] != "J" for x, _ in words]
        v[flip] = v[flip, ::-1]
        return v

    return {
        s: {field: col(s, field) for field in ("factors", *ref.MIRRORS)}
        for s in p.SOURCES
    }


def breakdown(rec, measures, site, j):
    x = rec["factors"][:, j]
    peer = rec["factors"][:, 1 - j]
    t = decompose(x, peer)
    ratio_parts = {
        k: ratio(t[k], t["reference"])
        for k in ("gate", "up", "interaction", "rounding", "total")
    }
    ratio_parts["unrounded"] = ratio(t["unrounded"], t["exact_reference"])
    count = {
        k: signed(t[k])
        for k in ("gate", "up", "interaction", "rounding", "total", "unrounded")
    }
    d = corners(peer)["original"] - corners(x)["original"]
    observations = {}
    series = {}
    for label in ref.MIRRORS:
        mode = label.split(".")[0]
        vals = rec[label][:, j]
        delta = vals[:, 1] - vals[:, 0]
        w, we = project(vals, 2)
        residual, re = project(vals, 5)
        origin = "clean" if mode == "insert" else site
        gaps = {
            k: (v[site + ":" + label] - v[origin])[:, j] for k, v in measures.items()
        }
        shifts = dict(product=delta, column=w, residual=residual, **gaps)
        observations[label] = {
            "average": {k: float(v.mean()) for k, v in shifts.items()},
            "toward": {
                k: ratio(shifts[k] * d, t["reference"])
                for k in ("product", "column", "residual")
            },
            "alignment": {
                k: signed(v * delta) for k, v in shifts.items() if k != "product"
            },
            "zero_change": {
                "column": int((we == 0).sum()),
                "residual": int((re == 0).sum()),
            },
            "undefined_axis": int((vals[:, 6] == 0).sum()),
        }
        for k in ("product", "column", "residual"):
            t[label + "." + k] = shifts[k] * d
        series[label] = shifts
    joint = {}
    for mode in ref.MODES:
        v = {
            k: series[mode + ".both"][k]
            - series[mode + ".gate"][k]
            - series[mode + ".up"][k]
            for k in series[mode + ".both"]
        }
        joint[mode] = {k: float(a.mean()) for k, a in v.items()}
    check(
        np.allclose(t["total"], t["insert.both.product"])
        and np.allclose(t["total"], -t["repair.both.product"]),
        "reversal",
    )
    return {
        "ratio": ratio_parts,
        "counts": count,
        "stages": observations,
        "joint_residual": joint,
    }, t


def detail(trace, cell, panel):
    report = {}
    terms = {}
    for j, letter in enumerate(panel):
        report[letter] = {}
        for site, rec in trace.items():
            result, a = breakdown(rec, cell[1], site, j)
            check(
                np.isclose(
                    result["ratio"]["total"],
                    cell[0]["endings"][letter]["ratio"][site]["product"],
                    rtol=1e-5,
                    atol=1e-7,
                ),
                "same signed fraction",
            )
            report[letter][site] = result
            if not j:
                terms[site] = a
    return report, terms


def load(root):
    check(
        preflight.read(root / "pivot-corners-inputs.json") == p.spec(), "study manifest"
    )
    prior, hashes = ref.load(root)
    jobs = []
    for j in range(3):
        job = r.screen.raw.read(root / f"pivot-390/corners-{j}.json", hashes)
        previous = preflight.read(root / f"pivot-389/splithead-{j}.json")
        check(
            job["spec"] == p.spec()
            and job["job"] == j
            and job["prior"] == hashes[f"pivot-389/splithead-{j}.json"]
            and job["source"] == previous["source"]
            and job["weights"] == previous["weights"]
            and job["permutation_layers"] == 40
            and job["undo_layers"] == 2
            and job["pilot_undo_layers"] == 0
            and r.digest(job["tokens"])
            and len(job["rows"]) == 10,
            "worker",
        )
        for rec, row in zip(job["rows"][:6], prior[j], strict=True):
            validate(rec["trace"], row)
        jobs.append(job["rows"])
    return jobs, prior, hashes


def main(root=p.ROOT):
    jobs, prior, hashes = load(root)
    cells = {}
    for i, panel in enumerate(p.PANELS):
        for j, frame in enumerate(p.prev.FRAMES):
            recorded = ref.cell(prior, i, frame)
            meta = collect(jobs, p.prev.pairs()[96 * i : 96 * (i + 1)], 3 * i + j)
            data, _ = detail(meta, recorded, panel)
            cells[panel + "." + frame] = {
                "eligible": recorded[0]["eligible"],
                "data": data,
            }
    return {"spec": p.spec(), "hashes": hashes, "pilot": pilot(jobs), "cells": cells}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
