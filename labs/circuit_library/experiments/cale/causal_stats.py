"""Paired inference on pre-specified panels, without a model or an answer judge."""

from collections import Counter

import numpy as np

from experiments.cale import causal_ifeval as ci
from experiments.cale import causal_plan as p
from experiments.cale import ifeval_original as original

DRAWS = 10000


def check(ok, why):
    if not ok:
        raise ValueError(why)


def interval(d, rng, *, stratified=False):
    x = np.asarray(d, np.float64)
    check(x.ndim == 1 and len(x) > 0 and np.isfinite(x).all(), "invalid differences")
    if stratified:
        check(len(x) % 2 == 0, "unbalanced trials")
    # Each element is already a paired difference, including the average over seeds.
    samples = np.zeros(DRAWS)
    for panel in np.split(x, 2 if stratified else 1):
        for chunk in np.array_split(samples, 20):
            chunk += rng.choice(panel, (len(chunk), len(panel))).sum(axis=1)
    lo, hi = np.quantile(samples / len(x), [0.025, 0.975])
    return [round(v * 100, 4) for v in (lo, x.mean(), hi)]


def correct(rows, scores):
    keys = [r["id"] for r in rows]
    truth = [r["gold"] for r in rows]
    check(set(keys) == set(scores) and len(scores) == len(keys), "question mismatch")
    a = np.asarray([scores[k] for k in keys], float)
    check(a.shape == (len(keys), 4) and np.isfinite(a).all(), "invalid logits")
    return (a.argmax(1) == truth).astype(float)


def check_criterion(drop, excess, spill):
    return bool(
        drop >= 0.15 - 1e-10 and excess >= 0.10 - 1e-10 and spill <= 0.05 + 1e-10
    )


def trials(rows, scores, group):
    check(
        all(r["phase"] == ("a" if i < 192 else "b") for i, r in enumerate(rows)),
        "panel order",
    )
    rng = np.random.default_rng(7315)
    hits = {k: correct(rows, v) for k, v in scores.items()}
    ids = [group + f"-random{i}" for i in range(len(p.SEEDS))]
    matched = group + "-matched"
    random = np.mean([hits[k] for k in ids], axis=0)
    tables = {}
    for phase in ("a", "b", "pooled"):
        masks = {
            g: np.array(
                [
                    r["group"] == g and (phase == "pooled" or r["phase"] == phase)
                    for r in rows
                ]
            )
            for g in p.GROUPS
        }
        use = masks[group]
        n = int(use.sum())
        check(
            n == (96 if phase == "pooled" else 48)
            and all(m.sum() == n for m in masks.values()),
            "unbalanced",
        )
        base, target = hits["base"], hits[group]
        delta = base - target
        gain = random - target
        worst = max(0.0, max(delta[m].mean() for g, m in masks.items() if g != group))
        passed = check_criterion(delta[use].mean(), gain[use].mean(), worst)
        table = {
            "n": n,
            "passes_thresholds": passed,
            "correct": {
                k: {g: int(v[m].sum()) for g, m in masks.items()}
                for k, v in hits.items()
            },
            "target_loss_pp": 100 * delta[use].mean(),
            "excess_pp": 100 * gain[use].mean(),
            "excess_activity_matched_pp": 100 * (hits[matched] - target)[use].mean(),
            "worst_other_loss_pp": 100 * worst,
        }
        if phase == "pooled":
            deltas = {
                "target_loss": delta,
                "excess": gain,
                "vs_activity_matched": hits[matched] - target,
            }
            if "patch" in hits:
                deltas.update(
                    {
                        "reinsertion": hits["reinsert"] - hits["joint"],
                        "patch_vs_joint": hits["patch"] - hits["joint"],
                        "patch_vs_swapped": hits["patch"] - hits["swap"],
                    }
                )
            table["paired_pp"] = {
                k: interval(v[use], rng, stratified=True) for k, v in deltas.items()
            }
            table["control_loss_pp"] = {
                g: interval(delta[m], rng, stratified=True)
                for g, m in masks.items()
                if g != group
            }
        tables[phase] = table
    tables["both"] = all(tables[k]["passes_thresholds"] for k in ("a", "b"))
    return tables


def verify_scores(d, keys, constraints):
    check(
        (d["source"], d["sha"], d["limit"]) == (ci.REV, ci.DATA, ci.LIMIT),
        "IFEval provenance",
    )
    check(
        d["keys"] == keys
        and d["constraints"] == constraints
        and len(set(keys)) == len(constraints) == len(keys),
        "IFEval order",
    )
    for level in ("strict", "loose"):
        v = d[level]
        check(len(v["hits"]) == len(keys), "IFEval count")
        for h, c in zip(v["hits"], constraints, strict=True):
            check(len(h) == len(c) > 0 and set(h) <= {"0", "1"}, "IFEval bits")
        check(
            v["prompts"] == sum("0" not in h for h in v["hits"])
            and v["instructions"] == sum(h.count("1") for h in v["hits"]),
            "IFEval totals",
        )


def paired_truncation(reference, edited):
    """Separate failures on completed answers from those accompanying a token limit."""
    keys = reference["keys"]
    check(edited["keys"] == keys, "unpaired replies")
    old = set(reference["capped"])
    new = set(edited["capped"])
    out = {
        label: {"prompts": 0, "won": 0, "lost": 0, "base": 0, "edited": 0}
        for label in ("complete", "original_only", "edited_only", "both")
    }
    for k, a, b in zip(
        keys, reference["strict"]["hits"], edited["strict"]["hits"], strict=True
    ):
        label = (
            ("both" if k in new else "original_only")
            if k in old
            else ("edited_only" if k in new else "complete")
        )
        part = out[label]
        part["prompts"] += 1
        ok = "0" not in a
        after = "0" not in b
        part["base"] += int(ok)
        part["edited"] += int(after)
        part["won"] += int(not ok and after)
        part["lost"] += int(ok and not after)
    return out


def summarize_ifeval(all_runs):
    ref = all_runs["q3"]
    keys = ref["keys"]
    groups = ref["constraints"]
    types = {t for row in groups for t in row}
    check(
        (len(keys), sum(map(len, groups)), len(types)) == (541, 834, 25),
        "incomplete benchmark",
    )
    from types import SimpleNamespace

    sample = ci.coverage(
        [
            SimpleNamespace(key=k, instruction_id_list=c)
            for k, c in zip(keys, groups, strict=True)
        ]
    )
    result = {}
    for name, run in all_runs.items():
        check(
            name == run["name"] and name in ci.DENSE + ci.COMPACT + (original.NAME,),
            "benchmark condition",
        )
        sub = name in ci.COMPACT
        order = [r.key for r in sample] if sub else keys
        constraints = [groups[keys.index(k)] for k in order]
        verify_scores(run, order, constraints)
        item = {k: run[k] for k in ("truncated", "empty", "unique")}
        item.update(
            n=len(order),
            constraints=sum(map(len, constraints)),
            types=len({t for row in constraints for t in row}),
        )
        if not sub:
            item["by_token_limit"] = paired_truncation(ref, run)
        keep = [run["keys"].index(r.key) for r in sample]
        item["sample"] = {
            level: {
                "prompts": sum("0" not in run[level]["hits"][j] for j in keep),
                "instructions": sum(run[level]["hits"][j].count("1") for j in keep),
            }
            for level in ("strict", "loose")
        }
        item["sample"]["capped"] = sum(r.key in run["capped"] for r in sample)
        for mode in ("strict", "loose"):
            summary = run[mode]
            hit = np.array(["0" not in s for s in summary["hits"]], float)
            item[mode] = {
                "prompts": summary["prompts"],
                "instructions": summary["instructions"],
            }
            counts = Counter()
            ok = Counter()
            for bits, row in zip(summary["hits"], constraints, strict=True):
                for b, t in zip(bits, row, strict=True):
                    counts[t] += 1
                    ok[t] += int(b)
            item[mode]["per_type"] = {t: [ok[t], counts[t]] for t in sorted(counts)}
            if name != "q3":
                prior = np.array(
                    ["0" not in ref[mode]["hits"][keys.index(k)] for k in order], float
                )
                diff = hit - prior
                item[mode]["vs_q3"] = {
                    "original": int(prior.sum()),
                    "lost": int((diff < 0).sum()),
                    "won": int((diff > 0).sum()),
                }
                if not sub:
                    item[mode]["vs_q3"]["paired_pp"] = interval(
                        diff, np.random.default_rng(2909)
                    )
                if name == "q3-target":
                    baseline = all_runs["q3-random"][mode]["hits"]
                    item[mode]["vs_random_pp"] = interval(
                        hit - np.array(["0" not in v for v in baseline]),
                        np.random.default_rng(2909),
                    )
            if sub and original.NAME in all_runs:
                main = all_runs[original.NAME]
                prior = np.array(
                    ["0" not in main[mode]["hits"][keys.index(k)] for k in order], float
                )
                item[mode]["vs_original_sample"] = {
                    "n": len(order),
                    "base": int(prior.sum()),
                    "lost": int((prior > hit).sum()),
                    "won": int((prior < hit).sum()),
                }
        result[name] = item
    return result
