"""Verify component contrasts without conditioning the sample on intervention success."""

import json

import numpy as np

from experiments.cale import lab_plan, preflight, spacing_data
from experiments.cale import limb_data as data
from experiments.cale import limb_plan as p
from experiments.cale.causal_stats import check
from experiments.cale.recombine_data import strength


def diagnostics(rows):
    records = [r["checks"] for r in rows]
    summary = {}
    for k in (*p.TAGS, "z"):
        a = np.array([r["changed"][k] for r in records])
        check(
            a.shape == (96, 3)
            and a.dtype.kind in "iu"
            and a.min() >= 0
            and (a <= [55, 1, 38]).all(),
            "counts",
        )
        summary[k] = {
            "changed": (a > 0).sum(0).tolist(),
            "min": a.min(0).tolist(),
            "max": a.max(0).tolist(),
        }
    later = (
        all(v["max"][0] == 0 for v in summary.values())
        and summary["r"]["min"][1] == 1
        and summary["a"]["min"][2] > 0
        and summary["z"]["min"][2] > 0
        and all(summary[k]["max"][2] == 0 for k in ("r", "g"))
    )
    wrong = np.array([[r["wrong_input"], r["wrong_output"]] for r in records])
    check(np.isfinite(wrong).all(), "wrong")
    result = {
        "positions": summary,
        "later": later,
        "wrong_max": np.abs(wrong - 1).max(0).tolist(),
    }
    for name in p.MODES:
        logs = [v[name] for v in records]
        lengths = np.array([v["length"] for v in logs])
        cos = np.array([v["cos"] for v in logs])
        err = np.array([v["error"] for v in logs])
        moved = np.array([[r[name + "." + key] for key in ("v", "w")] for r in records])
        check(
            lengths.shape == (96, 1, 1)
            and cos.shape == (96, 2, 1, 1)
            and moved.shape == (96, 2, 2)
            and all(np.isfinite(v).all() for v in (lengths, cos, err, moved)),
            "directions",
        )
        result[name] = {
            "min_length": float(lengths.min()),
            "max_abs_cos": float(abs(cos).max()),
            "max_error": float(abs(err).max()),
            "move_error": float(abs(moved[:, :, 0] - 1).max()),
            "move_cos": float(moved[:, :, 1].min()),
            "matched": bool(
                lengths.min() > 0
                and abs(cos).max() < 0.95
                and abs(err).max() <= 1e-9
                and abs(moved[:, :, 0] - 1).max() <= 0.02
                and moved[:, :, 1].min() > 0.99
            ),
        }
    return result


def pairs(tag, background):
    bit = 1 << p.TAGS.index(tag)
    masks = range(32) if background == "u" else p.CUTS
    return [
        (background + str(i), background + str(i + bit))
        for i in masks
        if not i & bit and i + bit in masks
    ]


def comparisons(z, y):
    new = {k: strength(v, y[:, 1]) for k, v in z.items()}
    old = {k: strength(v, y[:, 0]) for k, v in z.items()}
    terms = {}
    for metric in ("choice", "margin"):
        terms[f"site.{metric}.l"] = old["l"][metric]
        terms[f"late.{metric}.t0"] = old["t0"][metric]
        terms[f"late.{metric}.u31"] = new["u31"][metric]
        terms[f"late.{metric}.t31_vs_t0"] = new["t31"][metric] - new["t0"][metric]
        terms[f"late.{metric}.u0_vs_u31"] = old["u0"][metric] - old["u31"][metric]
        for tag, k, d, refs in (
            ("site", "plus", new, ("l", "alone", "minus", "wrong")),
            (
                "pass",
                "u1",
                new,
                (
                    "u0",
                    "u2",
                    "u4",
                    "u8",
                    "u16",
                    "t0",
                    "pass.wrong",
                    "pass.rot0",
                    "pass.rot1",
                    "pass.v",
                    "pass.w",
                ),
            ),
            (
                "cut",
                "t30",
                old,
                (
                    "t31",
                    "t29",
                    "t27",
                    "t23",
                    "t15",
                    "u31",
                    "cut.rot0",
                    "cut.rot1",
                    "cut.v",
                    "cut.w",
                ),
            ),
        ):
            value = d[k][metric]
            terms[f"{tag}.{metric}.target"] = value
            for ref in refs:
                terms[f"{tag}.{metric}.vs_{ref}"] = value - d[ref][metric]
        for bg in ("u", "t"):
            for k, v in pairs("r", bg):
                terms[f"r.{metric}.{v}_vs_{k}"] = new[v][metric] - new[k][metric]

    def gap(k):
        i = np.arange(len(y))
        return z[k][i, y[:, 1]] - z[k][i, y[:, 0]]

    terms["site.interaction"] = gap("plus") - gap("l") - gap("alone") + gap("0")
    return terms


def describe(z, y):
    info = {}
    for k, v in z.items():
        i = 2 if k.startswith("second.") or k in ("2", "3") else 0
        a, b = [strength(v, y[:, j]) for j in (i, i + 1)]
        info[k] = {
            "old": int((a["choice"] > 0).sum()),
            "new": int((b["choice"] > 0).sum()),
            "ties": int((a["win"] == 4).sum()),
            "new_margin": round(float(b["margin"].mean()), 8),
        }
    return info


def describe_factors(z, y):
    def wins(k):
        return strength(z[k], y[:, 1])["choice"] > 0

    stats = {}
    for tag in p.TAGS:
        changes = []
        for a, b in pairs(tag, "u"):
            changes.append(wins(b).astype(int) - wins(a).astype(int))
        diff = np.stack(changes)
        stats[tag] = {
            "gained": int((diff > 0).sum()),
            "lost": int((diff < 0).sum()),
            "pairs": diff.size,
            "all_backgrounds": int((diff > 0).all(0).sum()),
            "range": [int(diff.sum(1).min()), int(diff.sum(1).max())],
        }
    return stats


def patterns(z, y):
    def target(k, idx):
        return strength(z[k], y[:, idx])["choice"] > 0

    switch = target("l", 0) & target("plus", 1)
    residual = target("u1", 1) & target("t30", 0)
    strip = target("late.on", 0) & target("late.off", 1)
    hits = switch & residual
    masks = {
        pair: (y[:, 0] == ord(pair[0]) - 65) & (y[:, 1] == ord(pair[1]) - 65)
        for pair in p.PAIRS
    }
    check(all(t.sum() == 16 for t in masks.values()), "letter balance")
    measures = {
        "switch": switch,
        "residual": residual,
        "joint": hits,
        "both_routes": hits & strip,
        "first_l": target("l", 1),
        "first_alone": target("alone", 1),
        "first_plus": target("plus", 1),
        "second_l": target("second.l", 3),
        "second_alone": target("second.alone", 3),
        "second_plus": target("second.plus", 3),
    }
    return {
        k: {"n": int(t.sum()), **{m: int((v & t).sum()) for m, v in measures.items()}}
        for k, t in {"all": np.ones(len(y), bool), **masks}.items()
    }


def assess(rows, y, z):
    meta = diagnostics(rows)
    tests = spacing_data.tests(comparisons(z, y))
    flags = {
        key: all(v["pass"] for name, v in tests.items() if name.startswith(key + "."))
        for key in ("site", "pass", "cut", "r", "late")
    }
    site = flags["site"] and meta["wrong_max"][0] <= 0.02
    selective = site and flags["late"] and meta["later"]
    endpoints = (
        selective
        and flags["pass"]
        and flags["cut"]
        and meta["wrong_max"][1] <= 0.02
        and all(meta[k]["matched"] for k in p.MODES)
    )
    return {
        "tests": tests,
        "statistical": flags,
        "diagnostics": meta,
        "counts": describe(z, y),
        "patterns": patterns(z, y),
        "descriptive": describe_factors(z, y),
        "verdict": {
            "site": site,
            "suffix_transport": meta["later"],
            "selective": selective,
            "endpoints": endpoints,
            "residual": endpoints and flags["r"],
        },
    }


def main(root):
    gate = data.main(root)
    check(
        gate["eligible"] and gate == preflight.read(p.ROOT / "limb-native.json"),
        "eligibility",
    )
    originals, _ = data.load(root, "base")
    raw, hashes = data.load(root, "edit")
    groups = {}
    for g in p.COHORTS:
        rows, y, z = data.group(raw, g)
        for r, prior in zip(rows, data.group(originals, g)[0], strict=True):
            data.replay(r, prior)
        groups[g] = assess(rows, y, z)
    return {
        "hashes": hashes,
        "inputs": lab_plan.digest(p.inputs()),
        "native": lab_plan.digest(gate),
        "groups": groups,
        "verdict": {
            k: all(v["verdict"][k] for v in groups.values())
            for k in groups["228"]["verdict"]
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(p.ROOT), indent=2, allow_nan=False))
