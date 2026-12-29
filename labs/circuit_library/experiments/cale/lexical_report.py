"""Audit static input edits and their proposed two-label mediator at layer 23."""

import json

import numpy as np

from experiments.cale import lab_plan, match_data, match_report, preflight
from experiments.cale import lexical_plan as plan
from experiments.cale import recombine_data as d
from experiments.cale import recombine_plan as p
from experiments.cale import recombine_report as prior
from experiments.cale.causal_stats import check

KEYS = ("base", *plan.ARMS)
OTHER = ("token", "ngram", "joint")
VIEWS = prior.VIEWS


def certificate():
    check(preflight.read(p.ROOT / "lexical-plan.json") == plan.RULES, "changed plan")
    cpu = preflight.read(p.ROOT / "lexical-cpu.json")
    replay = preflight.read(p.ROOT / "lexical-replay.json")
    check(
        cpu["model"] == preflight.REVISION
        and cpu["plan"] == lab_plan.digest(plan.RULES)
        and replay["cpu"] == lab_plan.digest(cpu)
        and replay["inputs"] == {str(s): 1536 for s in p.SEEDS}
        and replay["exact_joint"] is True
        and replay["exact_undo"] is True
        and replay["sides"] == list(p.SIDES)
        and replay["tables"] == list(plan.TABLES),
        "CPU replay",
    )
    for seed in p.SEEDS:
        proof = cpu["checks"][str(seed)]
        check(
            proof["inputs"] == p.INPUTS[seed]
            and proof["rows"] == lab_plan.digest(p.generate(seed))
            and proof["counts"]
            == {s: {"token": 3072, "ngram": 122880} for s in p.SIDES},
            "invalid input",
        )
    for i, side in enumerate(p.SIDES):
        for table, n in (("token", 4), ("ngram", 160)):
            rows = cpu["weight_rows"][side][table]
            check(
                rows["count"] == n // (i + 1)
                and len(rows["controls"]) == 2
                and all(
                    0 <= k["relative_error"] <= 0.01 and 0 <= k["max_abs_cosine"] <= 0.4
                    for k in rows["controls"]
                ),
                "weight control",
            )
    return lab_plan.digest(replay)


def half(seed, side, replay):
    records, base, hashes, _ = d.source(seed)
    scores = np.full((len(KEYS), 1536, 4), np.nan)
    refs = []
    for job in range(3):
        trial = preflight.read(p.ROOT / f"lexical-{seed}-{side}-{job}.json")
        ix = [i for i, r in enumerate(records) if r["block"] % 3 == job]
        check(
            trial["seed"] == seed
            and trial["side"] == side
            and trial["job"] == job
            and trial["replay"] == replay
            and trial["reference"] == hashes[job]
            and trial["ids"] == [records[i]["id"] for i in ix]
            and trial["keys"] == list(KEYS),
            "trial identity",
        )
        x = np.asarray(trial["scores"])
        check(
            x.shape == (len(KEYS), 512, 4) and np.array_equal(x[0], base[ix]),
            "native score",
        )
        scores[:, ix] = x
        times = trial["seconds"]
        logs = trial["logs"]
        check(
            len(times) == 5
            and np.isfinite(times).all()
            and min(np.diff([0, *times])) >= 0
            and len(logs) == 64,
            "trial trace",
        )
        for record in logs:
            check(
                np.array_equal(
                    match_data.rotations(record["block"], 2),
                    match_data.rotations(record["keep"], 2),
                ),
                "opposite changes",
            )
            check(
                len(record["outside"]) == 8
                and all(0 <= v <= 92 for v in record["outside"]),
                "complement",
            )
        refs.append(
            {
                "file": lab_plan.digest(trial),
                "reference": hashes[job],
                "seconds": times[-1],
                "max_error": max(
                    v[arm]["error"] for v in logs for arm in ("block", "keep")
                ),
            }
        )
    check(np.isfinite(scores).all(), "incomplete scores")
    return scores.reshape(len(KEYS), 48, 4, 8, 4), refs


def validate(x, base):
    check(
        set(x) == set(KEYS)
        and all(np.array_equal(x[k], base) for k in ("base", "undo", "revert"))
        and np.array_equal(x["rescue"], x["token"]),
        "restoration failure",
    )


def prepare(group, stamp):
    base, refs, gold = d.original(group)
    sources = {}
    edits = {}
    for side in p.SIDES:
        data = [half(s, side, stamp) for s in p.COHORTS[group]]
        sources[side] = [item for _, records in data for item in records]
        check([v["reference"] for v in sources[side]] == refs, "mixed sources")
        scores = np.concatenate([s for s, _ in data], axis=1)
        edits[side] = dict(zip(KEYS, scores, strict=True))
        validate(edits[side], base)
        edits[side]["peer"] = prior.reference(base, side)
    left = gold["original"] < 2
    z = {
        k: prior.combine(edits["left"][k], edits["right"][k], left)
        for k in (*KEYS, "peer")
    }
    for k in (*OTHER, "peer"):
        z["other." + k] = prior.combine(edits["left"][k], edits["right"][k], ~left)
    return z, gold, sources


def contrasts(z, original, swapped):
    up = {k: d.strength(x, swapped) for k, x in z.items()}
    down = {k: d.strength(x, original) for k, x in z.items()}
    out = {}
    for metric in match_report.METRICS:
        for arm in ("token", "joint"):
            out[f"weight.direction.{arm}.{metric}"] = up[arm][metric]
        for arm in ("ngram", *("other." + k for k in OTHER)):
            out[f"weight.preserve.{arm}.{metric}"] = down[arm][metric]
        out[f"path.direction.keep.{metric}"] = up["keep"][metric]
        out[f"path.direction.block.{metric}"] = down["block"][metric]
        for stage, arm, endpoint, controls in (
            (
                "weight",
                "token",
                "peer",
                (
                    "base",
                    "ngram",
                    "token.n0",
                    "token.n1",
                    "ngram.n0",
                    "ngram.n1",
                    "other.token",
                ),
            ),
            ("weight", "ngram", "base", ("token", "joint")),
            ("path", "block", "base", ("token", "near", "block.n0", "block.n1")),
            ("path", "keep", "peer", ("base", "block", "keep.n0", "keep.n1")),
            ("path", "keep", "token", ("base", "block", "keep.n0", "keep.n1")),
        ):
            # Use the exchanged-vs-strongest margin for distances in both directions.
            error = match_report.distance(up[arm], up[endpoint], metric)
            for control in controls:
                name = f"{stage}.{arm}.{endpoint}.{control}.{metric}"
                out[name + ".closer"] = (
                    match_report.distance(up[control], up[endpoint], metric) - error
                )
                if stage == "weight":
                    preference = up if arm == "token" else down
                    out[name + ".wins"] = (
                        preference[arm][metric] - preference[control][metric]
                    )
    check(len(out) == 76, "contrast count")
    return out


def grade(z, gold):
    y = gold["original"]
    swapped = gold["swapped"]
    check(np.array_equal(y ^ 1, swapped), "wrong swap")
    tests = prior.placements(contrasts(z, y, swapped), y)
    result = {}
    wins = {}
    for arm, x in z.items():
        up = d.strength(x, swapped)
        win = up["win"]
        wins[arm] = win
        result[arm] = {
            "original": int((win == y).sum()),
            "swapped": int((win == swapped).sum()),
            "ties": int((win == 4).sum()),
            "third": int(((win != y) & (win != swapped) & (win != 4)).sum()),
            "original_margin": float(d.strength(x, y)["margin"].mean()),
            "swapped_margin": float(up["margin"].mean()),
            "original_cells": (win == y).sum(0).tolist(),
            "swapped_cells": (win == swapped).sum(0).tolist(),
            "swapped_minus_original": float(
                np.mean(
                    np.take_along_axis(x, swapped[..., None], axis=-1)
                    - np.take_along_axis(x, y[..., None], axis=-1)
                )
            ),
        }
    drift = {}
    for prefix in ("", "other."):
        diff = abs(z[prefix + "peer"] - z[prefix + "joint"])
        drift[prefix + "joint"] = {
            "different_inputs": int((diff > 0).any(axis=-1).sum()),
            "max_logit_difference": float(diff.max()),
            "changed_winners": int(
                (wins[prefix + "peer"] != wins[prefix + "joint"]).sum()
            ),
        }
    exact = all(v["different_inputs"] == 0 for v in drift.values())
    flags = {"joint_exact": exact}
    for key, n in (("weight", 48), ("path", 28)):
        subset = [v for k, v in tests.items() if k.startswith(key + ".")]
        check(len(subset) == n, "incomplete decision")
        flags[key] = all(v[w]["pass"] for v in subset for w in VIEWS)
    flags["input_supported"] = exact and flags["weight"]
    flags["route_supported"] = flags["input_supported"] and flags["path"]
    changed = (wins["base"] == y) & (wins["token"] == swapped)
    routed = changed & (wins["block"] == y) & (wins["keep"] == swapped)
    return {
        "arms": result,
        "joint_drift": drift,
        "original_to_swapped": int(changed.sum()),
        "block_and_keep": int(routed.sum()),
        "tests": tests,
        "decision": flags,
    }


def build():
    stamp = certificate()
    native = preflight.read(p.ROOT / "recombine-native.json")
    check(
        lab_plan.digest(native) == plan.RULES["native"]
        and native == d.native()
        and all(row["pass"] for row in native.values()),
        "baseline",
    )
    groups = {}
    for group in p.COHORTS:
        z, gold, refs = prepare(group, stamp)
        groups[group] = grade(z, gold) | {"sources": refs}
    return {
        "replay": stamp,
        "plan": lab_plan.digest(plan.RULES),
        "groups": groups,
        "joint": {
            k: all(v["decision"][k] for v in groups.values())
            for k in ("input_supported", "route_supported")
        },
    }


if __name__ == "__main__":
    print(json.dumps(build(), allow_nan=False, separators=(",", ":")))
