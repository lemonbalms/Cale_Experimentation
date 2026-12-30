"""Reaudit 391 under two perpendicular local controls with no regrouping."""

import json

import numpy as np

from experiments.cale import pivot_bilinear_report as b
from experiments.cale import pivot_perp as p
from experiments.cale import preflight, trio_stats
from experiments.cale.causal_stats import check

REFERENCE = "cf3ffdf15089fe402cf363e66f3b1042f470ee2e51817c8fc7deb620caca1e16"
r = b.r


def geometry(table):
    n, mask, u, a, v, c = table.T
    check(
        np.array_equal(mask, np.rint(mask))
        and mask.min() >= 0
        and mask.max() < len(p.SHIFTS),
        "mask",
    )
    errors = []
    angles = []
    check(n.min() >= 0, "source length")
    for length, dot in ((u, a), (v, c)):
        check(
            length.min() >= 0
            and not length[n == 0].any()
            and (abs(dot) <= n * length * (1 + 1e-10)).all(),
            "control length",
        )
        ratio = np.divide(length, n, out=np.ones_like(length), where=n != 0)
        cosine = np.divide(
            abs(dot), n * length, out=np.zeros_like(n), where=n * length != 0
        )
        errors.append(abs(ratio - 1))
        angles.append(cosine)
    e = np.maximum(*errors)
    angle = np.maximum(*angles)
    bad = (e > 0.03) | (angle > 0.03)
    return {
        "stationary": int((n == 0).sum()),
        "max_error": float(e.max()),
        "max_cosine": float(angle.max()),
        "bad": int(bad.sum()),
        "valid": bool(not bad.any()),
        "masks": np.bincount(mask.astype(int), minlength=len(p.SHIFTS)).tolist(),
    }


def load(root):
    check(preflight.read(root / "pivot-perp-inputs.json") == p.spec(), "manifest")
    hashes = {}
    report = r.screen.raw.read(root / "pivot-bilinear.json", hashes)
    hashes["pivot-bilinear.json"] = hashes.pop(root.name + "/pivot-bilinear.json")
    check(
        hashes["pivot-bilinear.json"] == REFERENCE and report["spec"] == p.prev.spec(),
        "original verdict",
    )
    hashes.update(report["hashes"])
    jobs = []
    for j in range(3):
        oldname = f"pivot-391/bilinear-{j}.json"
        raw = r.screen.raw.read(root / oldname, hashes)
        check(hashes[oldname] == report["hashes"][oldname], "unchanged scores")
        job = r.screen.raw.read(root / f"pivot-392/perp-{j}.json", hashes)
        check(
            job["spec"] == p.spec()
            and job["prior"] == hashes[oldname]
            and job["job"] == j
            and len(job["rows"]) == 8
            and all(
                job[k] == raw[k]
                for k in (
                    "weights",
                    "tokens",
                    "source",
                    "permutation_layers",
                    "undo_layers",
                )
            ),
            "matched worker",
        )
        for row, prior in zip(job["rows"], raw["rows"], strict=True):
            controls = row["controls"]
            check(set(controls) == set(p.KEYS), "complete edits")
            for k, v in controls.items():
                check(set(v["scores"]) == set(p.SIGNS), "directions")
                geom = r.numbers(v["geometry"], (64, 6))
                geometry(geom)
                energy = (
                    np.array(prior["trace"]["h5"][k])[:, 4]
                    if "." in k
                    else np.array(prior["extra"][k]["energy"])[:, 0]
                )
                check(
                    np.allclose(geom[:, 0] ** 2, energy, atol=0, rtol=1e-10),
                    "dose agreement",
                )
                base = prior["arms"]["h5" if k.startswith("repair") else "clean"][
                    "scores"
                ]
                for scores in v["scores"].values():
                    r.screen.validate(scores)
                    for field, data in base.items():
                        zero = energy == 0
                        check(
                            np.array_equal(
                                np.array(data)[zero], np.array(scores[field])[zero]
                            ),
                            "no movement",
                        )
            row["prior"] = prior
        jobs.append(job["rows"])
    return jobs, report, hashes


def cell(jobs, i, label):
    idx = i * 4 + p.prev.prev.LABELS.index(label)
    panel = p.prev.PANELS[i]
    words = p.prev.prev.reserve()[96 * i : 96 * (i + 1)]
    rows = [job[idx] for job in jobs]

    def read(items):
        # Restore the prespecified block order and keep J recipients only.
        v = (
            np.asarray(items)
            .reshape(3, 32, 2, -1)
            .transpose(1, 0, 2, 3)
            .reshape(96, 2, -1)
        )
        sides = np.array([int(a[-1] != "J") for a, _ in words])
        return v[np.arange(96), sides]

    y = np.array([ord(a[0]) - 65 if label.endswith("first") else 9 for a, _ in words])

    def measure(items):
        letters = read([v["letters"] for v in items])
        vals = read([v["values"] for v in items])
        ids = read([v["top"] for v in items])
        gap = letters[np.arange(96), y] - np.where(
            ids[:, 0] == y + 32, vals[:, 1], vals[:, 0]
        )
        return {"lead": gap, "diff": letters[:, 9] - letters[:, ord(panel[1]) - 65]}

    directions = {}
    quality = {}
    for key in p.KEYS:
        controls = [v["controls"][key] for v in rows]
        quality[key] = geometry(np.concatenate([v["geometry"] for v in controls]))
        actual = measure(
            [
                v["prior"]["arms"]["h5"]["local"][key]
                if "." in key
                else v["prior"]["extra"][key]["scores"]
                for v in rows
            ]
        )
        sign = -1 if key in ("insert.gate", "repair.up", "repair.both", "peer") else 1
        for side in p.SIGNS:
            sham = measure([v["scores"][side] for v in controls])
            directions[key + "." + side] = {
                n: sign * (x - sham[n]) for n, x in actual.items()
            }
    return quality, directions


def analyze(last, first, old):
    terms = {}
    for label, current in last[1].items():
        for metric in ("lead", "diff"):
            terms[label + "." + metric + ".margin"] = (current[metric], 0)
        terms[label + ".cue.margin"] = (current["diff"] - first[1][label]["diff"], 0)
    results = trio_stats.evaluate(terms, family=p.prev.FAMILY)
    geo = {k: last[0][k]["valid"] and first[0][k]["valid"] for k in p.KEYS}
    tests = {
        k: all(v["pass"] for name, v in results.items() if name.startswith(k + "."))
        for k in p.KEYS
    }
    origin = old["repeat"]
    keep = [
        v["pass"]
        for k, v in origin["contrasts"].items()
        if k.startswith("h5.")
        and "_mirror." not in k
        and not k.startswith(("h5.movement_product.", "h5.complement_product."))
    ]
    check(len(keep) > 50, "retained tests")
    native = old["verdict"]
    out = {k: native[k] for k in ("clean", "identity", "transfer", "strict")}
    quality = origin["quality"]["h5"]
    out["scores"] = (
        quality["origin"]
        and quality["cue"]
        and all(keep)
        and all(geo[k] and tests[k] for k in p.KEYS if "." in k)
    )
    for key in ("linear", "peer"):
        raw = [
            v["pass"]
            for k, v in old["contrasts"].items()
            if k.startswith(key + ".") and ".control." not in k
        ]
        check(len(raw) == 3, "raw edit")
        out[key] = native["clean"] and all(raw) and geo[key] and tests[key]
    out["mechanism"] = all(v for k, v in out.items() if k != "strict")
    return {
        "last": last[0],
        "first": first[0],
        "geometry": geo,
        "comparisons": tests,
        "contrasts": results,
        "retained": len(keep),
        "original": native,
        "sensitivity": out,
    }


def main(root=p.ROOT):
    jobs, old, hashes = load(root)
    cells = {}
    budget = old["tests"]
    for i, panel in enumerate(p.prev.PANELS):
        for cue in ("copy", "report"):
            key = panel + "." + cue + "_last"
            item = analyze(
                cell(jobs, i, cue + "_last"),
                cell(jobs, i, cue + "_first"),
                old["cells"][key],
            )
            cells[key] = item
            budget += len(item["contrasts"])
    check(budget <= p.prev.FAMILY and len(cells) == 4, "joint family")
    verdict = {
        k: all(v["sensitivity"][k] for v in cells.values()) for k in old["verdict"]
    }
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "tests": budget,
        "original": old["verdict"],
        "sensitivity": verdict,
        "cells": cells,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
