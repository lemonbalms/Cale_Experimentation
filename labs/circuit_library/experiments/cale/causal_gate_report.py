"""Evaluate which gated head components carry the measured output shift."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.cale import causal_gate as p
from experiments.cale import causal_heads_report as h
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check, correct

FROZEN = "9e6b6ada44066ad25ad46c8bf1e9afc4afe75efc451713e0cc069abab2b37839"


def criterion(m, verb, scope):
    effects = {k: h.effect(m, verb, scope + "-" + k) for k in p.PARTS}
    rows = {k: h.paired(x) for k, x in effects.items()}
    checks = {
        "both_minus_ignored": h.paired(
            effects["both"] - np.abs(m["ignored"] - m["base"])
        ),
        "core_minus_gate": h.paired(effects["core"] - effects["gate"]),
        "prefix_minus_receiver": h.paired(effects["prefix"] - effects["receiver"]),
    }
    half = {
        k: h.paired(effects[k] - 0.5 * effects["both"])["panels"]
        for k in ("core", "prefix")
    }
    native = float((-m["base"] - m["base"][:, [1, 0, 3, 2]]).mean())
    good = (
        native > 0
        and all(t["above_zero"] for t in checks.values())
        and all(rows[k]["positive"] and min(half[k]) >= 0 for k in half)
    )
    return {
        "effects": rows,
        "native": native,
        "comparisons": checks,
        "excess_half": half,
        "passes": good,
    }


def read_trials(out, p, frozen):
    rules = p.contract()
    check(
        preflight.read(out / "rules.json") == rules
        and lab_plan.digest(rules) == frozen,
        "changed protocol",
    )
    sets = p.weight.subsets(
        preflight.read(out.parent / p.weight.heads.NAME / "selection.json")
    )
    scores = {k: {} for k in p.ARMS}
    rows = p.rows()
    for shard in p.weight.order.SHARDS:
        batch = [r for r in rows if r["block"] % 3 == int(shard)]
        d = preflight.read(out / f"part-{shard}.json")
        check(
            d["rules"] == frozen
            and d["heads"] == sets
            and d["rows"] == lab_plan.digest(batch),
            "bad shard",
        )
        check(
            set(d["scores"]) == set(scores)
            and d["scores"]["noop"] == d["scores"]["base"],
            "failed invariant",
        )
        for k, v in d["scores"].items():
            correct(batch, v)
            scores[k].update(v)

    return rows, scores


def report(out):
    rows, scores = read_trials(out, p, FROZEN)
    result = {"rules": FROZEN, "scores": lab_plan.digest(scores)}
    for g in ("ko", "en"):
        m, counts = h.measures(rows, scores, g)
        result[g] = {"counts": counts}
        for scope in ("one", "set"):
            result[g][scope] = {v: criterion(m, v, scope) for v in ("hold", "send")}
    for scope in ("one", "set"):
        result[scope] = all(
            result[g][scope][v]["passes"]
            for g in ("ko", "en")
            for v in ("hold", "send")
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "out", type=Path, nargs="?", default=Path(__file__).with_name(p.NAME)
    )
    print(json.dumps(report(parser.parse_args().out), indent=2))
