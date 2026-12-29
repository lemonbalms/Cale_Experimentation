"""Offline native qualification and checks of all recorded span interventions."""

import json
import sys
from pathlib import Path

import numpy as np

from experiments.cale import flank_baseline as ref
from experiments.cale import lab_plan, match_data, preflight
from experiments.cale import recombine_data as d
from experiments.cale import span_plan as p
from experiments.cale.causal_stats import check


def original(root, group):
    rows, base, refs = [], [], []
    for seed in p.COHORTS[group]:
        local = p.generate(seed)
        values, hashes = ref.reference(root / p.SEEDS[seed], p, local)
        rows.extend(local)
        base.append(values)
        refs.extend(hashes)
    return rows, np.concatenate(base).reshape(*d.SHAPE, 4), refs


def native(root=p.ROOT):
    check(p.unique() == 8976, "overlap")
    out = {}
    for group in p.COHORTS:
        rows, z, refs = original(root, group)
        gold = np.array([r["prompt_gold"] for r in rows]).reshape(d.SHAPE)
        out[group] = d.grade(z, gold) | {"references": refs}
    return out


def gate(root):
    saved = preflight.read(root / "span-native.json")
    check(set(saved) == set(p.COHORTS), "missing cohort")
    for group in p.COHORTS:
        rows, z, refs = original(root, group)
        gold = np.array([r["prompt_gold"] for r in rows]).reshape(d.SHAPE)
        fresh = d.grade(z, gold)
        check(
            saved[group]["references"] == refs
            and saved[group]["pass"]
            and fresh["pass"]
            and all(
                fresh[k] == saved[group][k]
                for k in ("cells", "paired", "correct", "ties")
            ),
            "native gate",
        )
    return saved


def identity(rows, refdata, job):
    return {
        "job": job,
        "seed": refdata["seed"],
        "rules": refdata["rules"],
        "reference": lab_plan.digest(refdata),
        "keys": p.KEYS,
        "ids": [r["id"] for r in rows if r["block"] % 3 == job],
    }


def verify_scores(a, base):
    check(
        a.shape == (len(p.KEYS), len(base), 4)
        and len(base) % 8 == 0
        and np.isfinite(a).all(),
        "score shape",
    )
    by = dict(zip(p.KEYS, a, strict=True))
    check(np.array_equal(by["base"], base), "wrong native")
    check(
        np.array_equal(by["full"], base[np.arange(len(base)) ^ 1]),
        "failed natural peer",
    )
    for cut in p.CUTS:
        for suffix in ("", ".fixed"):
            check(
                np.array_equal(by[cut + ".rescue" + suffix], by["l" + cut + suffix])
                and np.array_equal(by[cut + ".revert" + suffix], by["l" + suffix]),
                "path replay",
            )


def audit(logs):
    check(len(logs) == 64, "batch count")
    out = {}
    for cut, pos in (("j", p.J), ("r", p.R)):
        for what in ("edit", "block", "keep"):
            key = cut + "." + what
            values = [r[key] for r in logs]
            for v in values:
                match_data.rotations(v, len(pos))
                check(np.isfinite(v["cos"]).all(), "nonfinite cosines")
            out[key] = {
                "error": max(v["error"] for v in values),
                "min_length": float(np.min([v["length"] for v in values])),
                "mean_cos": np.mean(
                    [v["cos"] for v in values], axis=(0, 2, 3)
                ).tolist(),
            }
    return out


def half(root, seed):
    rows = p.generate(seed)
    folder = root / p.SEEDS[seed]
    base, refs = ref.reference(folder, p, rows)
    all_scores = np.full((len(p.KEYS), len(rows), 4), np.nan)
    audits = []
    for job in range(3):
        part = preflight.read(folder / f"span-{job}.json")
        native_part = preflight.read(folder / f"plain-{job}.json")
        keys = identity(rows, native_part, job)
        check(
            keys["reference"] == refs[job]
            and all(part[k] == v for k, v in keys.items()),
            "trial identity",
        )
        ids = [i for i, r in enumerate(rows) if r["block"] % 3 == job]
        scores = np.asarray(part["scores"])
        verify_scores(scores, base[ids])
        all_scores[:, ids] = scores
        audits.append(
            {
                "reference": refs[job],
                "trial": lab_plan.digest(part),
                "controls": audit(part["logs"]),
            }
        )
    verify_scores(all_scores, base)
    return rows, all_scores, audits


if __name__ == "__main__":
    print(
        json.dumps(
            native(Path(sys.argv[1]) if len(sys.argv) > 1 else p.ROOT),
            indent=2,
            allow_nan=False,
        )
    )
