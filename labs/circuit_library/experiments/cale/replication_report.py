"""On CPU, validate 34 paired runs and resample over both masks and test items."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from experiments.cale import full, lab_plan, lab_verify, preflight
from experiments.cale import replication as rep

TRIAL = rep.TRIAL
REPORT = "replication-report.json"
ANSWERS = "replication-choices.json"


def merge(root, rows, signature=TRIAL):
    """Reject missing, overlapping, mixed-plan or differently batched conditions."""
    merged = {k: {} for k in rep.NAMES}
    details = []
    for j in range(rep.RULES["shards"]):
        expected = {r["id"] for r in rows[j :: rep.RULES["shards"]]}
        seen = set()
        layout = None
        peak = seconds = 0
        for path in sorted(root.glob(f"part-{j}-*.json")):
            record = preflight.read(path)
            arms = record["scores"]
            if (
                record["plan"] != signature
                or record["shard"] != j
                or not arms
                or set(arms) - set(rep.NAMES)
                or seen.intersection(arms)
            ):
                raise ValueError("wrong plan or duplicate condition")
            batches = record["batches"]
            flat = [i for batch in batches for i in batch]
            if (
                len(flat) != len(expected)
                or set(flat) != expected
                or any(not 0 < len(batch) <= rep.RULES["batch"] for batch in batches)
                or layout is not None
                and layout != batches
            ):
                raise ValueError("inconsistent batches")
            layout = batches
            peak = max(peak, record["peak"])
            seconds = max(seconds, record["seconds"])
            for name, arm in arms.items():
                if set(arm) != expected:
                    raise ValueError("incomplete or foreign panel")
                arr = np.array(list(arm.values()), dtype=float)
                if arr.shape != (len(expected), 4) or not np.isfinite(arr).all():
                    raise ValueError("invalid logits")
                merged[name].update(dict(zip(arm, arr.argmax(1).tolist(), strict=True)))
            seen.update(arms)
        if seen != set(rep.NAMES):
            raise ValueError("missing conditions")
        details.append(
            {
                "items": len(expected),
                "batches": len(layout),
                "layout": lab_plan.digest(layout),
                "seconds": round(seconds, 3),
                "peak_bytes": peak,
            }
        )
    return merged, details


def clusters(rows):
    by_group = {}
    for i, r in enumerate(rows):
        key = r.get("scope", r["group"])
        unit = int(r["id"].rsplit("-", 1)[1]) // 2 if r["group"] == "capital" else i
        by_group.setdefault(key, {}).setdefault(unit, []).append(i)
    groups = {}
    for k, units in by_group.items():
        pairs = k in {"country", "state"}
        if len(units) != (50 if pairs else 200) or any(
            len(v) != (2 if pairs else 1) for v in units.values()
        ):
            raise ValueError("wrong item clusters")
        groups[k] = np.array(list(units.values()))
    if set(groups) != {"country", "state", "math", "logic", "code", "sort"}:
        raise ValueError("missing stratum")
    return groups


def draws(rng, reps, n):
    """Each row contains counts after sampling n unit IDs with replacement."""
    picks = rng.integers(0, n, size=(reps, n))
    picks += np.arange(reps)[:, None] * n
    return np.bincount(picks.ravel(), minlength=reps * n).reshape(reps, n)


def bootstrap(correct, groups):
    # Each row is a model evaluated on exactly the same columns.
    reps = rep.RULES["resamples"]
    rng = np.random.default_rng(rep.RULES["bootstrap_seed"])
    weights = draws(rng, reps, len(rep.DRAWS))
    sample = np.zeros((reps, len(rep.NAMES)), dtype=np.int64)
    by_group = {}
    for key, units in groups.items():
        counts = draws(rng, reps, len(units))
        part = counts @ correct[:, units].sum(axis=2).T
        sample += part
        by_group[key] = (weights * part[:, 4:]).sum(axis=1) / len(rep.DRAWS) - part[
            :, 0
        ]
    by_group["capital"] = by_group["country"] + by_group["state"]
    fresh = (weights * sample[:, 4:]).sum(axis=1) / len(rep.DRAWS)
    return fresh, sample[:, :4], by_group


def interval(delta, samples):
    low, lower, high = np.percentile(samples, [2.5, 5, 97.5])
    return {
        "estimate": round(float(delta), 4),
        "ci95": [round(float(low), 4), round(float(high), 4)],
        "one_sided_lower95": round(float(lower), 4),
    }


def analyze(rows, labels):
    if set(labels) != set(rep.NAMES):
        raise ValueError("wrong arms")
    decoded = lab_verify.unpack_predictions(labels, rows)
    groups = clusters(rows)
    truth = np.array([r["gold"] for r in rows])
    answers = np.array([[decoded[key][r["id"]] for r in rows] for key in rep.NAMES])
    correct = (answers == truth).astype(np.int32)
    totals = correct.sum(axis=1)
    new = totals[4:]
    mu = new.mean()
    fresh, controls, paired_groups = bootstrap(correct, groups)
    scale = 100 / len(rows)
    differences = {}
    for j, name in enumerate(rep.NAMES[:4]):
        differences[name] = interval(
            scale * (mu - totals[j]), scale * (fresh - controls[:, j])
        )
    boundary = rep.RULES["margin_pp"]
    passed = bool(np.percentile(scale * (fresh - controls[:, 0]), 5) > -boundary)
    past = rep.RULES["previous_correct"]
    scores = {}
    indexes = {
        g: np.array([i for i, r in enumerate(rows) if r["group"] == g])
        for g in lab_plan.DOMAINS
    }
    for g in ("country", "state"):
        indexes[g] = groups[g].flatten()
    indexes["total"] = np.arange(len(rows))
    for j, name in enumerate(rep.NAMES):
        scores[name] = {k: int(correct[j, ids].sum()) for k, ids in indexes.items()}
    distribution = {}
    for k, ids in indexes.items():
        v = correct[4:, ids].sum(axis=1)
        distribution[k] = {
            "n": len(ids),
            "mean": round(float(v.mean()), 4),
            "std": round(float(v.std(ddof=1)), 4),
            "median": float(np.median(v)),
            "range": [int(v.min()), int(v.max())],
        }
    # Agreement measures refer to selected letters, not just the correctness bits.
    pair_matches = sum(int((a == b).sum()) for a, b in combinations(answers[4:], 2))
    hits = correct[4:].sum(0)
    return {
        "scores": scores,
        "distribution": distribution,
        "mean_accuracy_pct": interval(scale * mu, scale * fresh),
        "mean_minus_control_pp": differences,
        "exploratory_domain_vs_original_pp": {
            k: interval(
                100 * (correct[4:, indexes[k]].mean() - correct[0, indexes[k]].mean()),
                100 * v / len(indexes[k]),
            )
            for k, v in paired_groups.items()
        },
        "mean_minus_old_fixed_pp": interval(
            scale * (mu - past), scale * (fresh - past)
        ),
        "noninferior_to_original": passed,
        "previous_minus_original_pp": interval(
            scale * (totals[3] - totals[0]), scale * (controls[:, 3] - controls[:, 0])
        ),
        "counts": {
            "at_least_745": int(sum(new >= past)),
            "at_least_previous": int(sum(new >= totals[3])),
            "at_least_original": int(sum(new >= totals[0])),
            "within_2pp_point_only": int(sum((new - totals[0]) * scale >= -boundary)),
            "above_packed": int(sum(new > totals[1])),
            "above_math": int(sum(new > totals[2])),
        },
        "stability": {
            "all_right": int(sum(hits == len(rep.DRAWS))),
            "all_wrong": int(sum(hits == 0)),
            "mixed_correctness": int(sum((hits > 0) & (hits < len(rep.DRAWS)))),
            "mean_pairwise_agreement_pct": round(
                scale * pair_matches / (len(rep.DRAWS) * (len(rep.DRAWS) - 1) / 2), 4
            ),
            "same_letter_all": int((answers[4:] == answers[4]).all(axis=0).sum()),
        },
    }


def export(root, dest):
    rows, _, signature = rep.load(root)
    if signature != TRIAL:
        raise ValueError("different plan")
    preds, shards = merge(root, rows)
    labels = lab_verify.packed_predictions(preds, rows)
    report = {
        "plan": preflight.read(root / "plan.json"),
        "shards": shards,
        "analysis": analyze(rows, labels),
    }
    dest.mkdir(exist_ok=True, parents=True)
    full.dump(dest / ANSWERS, labels)
    full.dump(dest / REPORT, report)


def verify(dest, evidence):
    result = preflight.read(dest / REPORT)
    rows = rep.panel()
    if lab_plan.digest(result["plan"]) != TRIAL or result["plan"] != rep.plan(
        rows, rep.regenerate(evidence)
    ):
        raise ValueError("failed to reproduce frozen trial")
    if [s["items"] for s in result["shards"]] != [334, 333, 333]:
        raise ValueError("wrong shard counts")
    stats = analyze(rows, preflight.read(dest / ANSWERS))
    if stats != result["analysis"]:
        raise ValueError("incorrect analysis")
    print(
        "PASS",
        len(rows),
        "items",
        len(rep.DRAWS),
        "new seeds",
        len(rep.NAMES) * len(rows),
        "choices",
    )
    print("Mean accuracy (%)", stats["mean_accuracy_pct"])
    print("Change vs original (pp)", stats["mean_minus_control_pp"]["original"])
    print("Noninferior", stats["noninferior_to_original"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--study", type=Path)
    p.add_argument("--evidence", type=Path)
    a = p.parse_args()
    if a.study:
        export(a.study, a.dest)
    verify(a.dest, a.evidence or a.dest)
