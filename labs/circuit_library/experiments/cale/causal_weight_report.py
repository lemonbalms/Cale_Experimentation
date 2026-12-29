"""Paired per-task losses for fixed column ablations with exact restoration."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.cale import causal_weight as p
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check, correct

FROZEN = "38703826fd76f5cfc2970e82ed2c1d8a381be72325ac46236ebe01c3f4deeeab"


def paired(x):
    check(x.shape == (48, 2) and np.isfinite(x).all(), "bad pairs")
    rng = np.random.default_rng(p.SEED)
    panels = np.split(x.mean(1), 2)
    samples = np.mean([rng.choice(a, size=(10000, len(a))).mean(1) for a in panels], 0)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return {
        "ci": [float(lo), float(x.mean()), float(hi)],
        "panels": [float(a.mean()) for a in panels],
    }


def read(out):
    check(
        preflight.read(out / "rules.json") == p.contract()
        and lab_plan.digest(p.contract()) == FROZEN,
        "changed rules",
    )
    sets = p.subsets(preflight.read(out.parent / p.heads.NAME / "selection.json"))
    rows = p.items()
    scores = {k: {} for k in p.ARMS}
    norm = None
    for shard in p.order.SHARDS:
        part = [r for r in rows if r["block"] % 3 == int(shard)]
        d = preflight.read(out / f"part-{shard}.json")
        check(
            d["rules"] == FROZEN
            and d["rows"] == lab_plan.digest(part)
            and d["heads"] == sets,
            "trial mismatch",
        )
        if norm is None:
            norm = d["norms"]
        check(
            norm == d["norms"]
            and set(norm) == set(p.ARMS)
            and norm["base"] == norm["repaired"] == norm["noop"] == 0,
            "weight mismatch",
        )
        for k in ("one", "set"):
            check(
                norm[k] > 0 and abs(norm["scaled_" + k] / norm[k] - 1) < 0.01,
                "bad control norm",
            )
        z = d["scores"]
        check(
            set(z) == set(p.ARMS) and z["base"] == z["noop"] == z["repaired"],
            "restore mismatch",
        )
        for k, v in z.items():
            correct(part, v)
            scores[k].update(v)
    return rows, scores, sets, norm


def group_stats(rows, scores, g):
    batch = [r for r in rows if r["group"] == g]
    check(
        [r["block"] for r in batch] == [i for i in range(48) for _ in range(2)],
        "not paired",
    )
    y = np.array([r["gold"] for r in batch])
    margins = {}
    counts = {}
    for k, v in scores.items():
        z = np.array([v[r["id"]] for r in batch], dtype=float)
        gold = z[np.arange(len(z)), y]
        margins[k] = (gold - (z.sum(1) - gold) / 3).reshape(48, 2)
        hit = z.argmax(1) == y
        counts[k] = [int(hit.sum()), int(hit[:48].sum()), int(hit[48:].sum())]
    losses = {k: margins["base"] - v for k, v in margins.items()}
    table = {"correct": counts, "loss": {k: paired(x) for k, x in losses.items()}}
    for k, ref in (("one", "other"), ("set", "controls")):
        raw = paired(losses[k] - losses[ref])
        scaled = paired(losses[k] - losses["scaled_" + k])
        prop = table["loss"][k]
        ok = (
            min(counts["base"][1:]) > 12
            and counts[k][0] < counts["base"][0]
            and min(prop["panels"]) > 0
            and min(t["ci"][0] for t in (prop, raw, scaled)) > 0
        )
        table[k] = {"vs_control": raw, "vs_scaled": scaled, "passes": ok}
    return table, losses


def report(out):
    rows, scores, sets, norm = read(out)
    result = {
        "rules": FROZEN,
        "scores": lab_plan.digest(scores),
        "sets": sets,
        "norms": norm,
    }
    all_losses = {}
    for g in p.GROUPS:
        result[g], all_losses[g] = group_stats(rows, scores, g)
    for k in ("one", "set"):
        compare = {
            g + "-" + ctrl: paired(all_losses[g][k] - all_losses[ctrl][k])
            for g in ("en", "ko")
            for ctrl in ("copy", "compare")
        }
        passes = all(result[g][k]["passes"] for g in ("en", "ko"))
        result[k] = {
            "dependence": passes,
            "contrasts": compare,
            "selective": passes and all(t["ci"][0] > 0 for t in compare.values()),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "out", nargs="?", type=Path, default=Path(__file__).with_name(p.NAME)
    )
    print(json.dumps(report(parser.parse_args().out), indent=2))
