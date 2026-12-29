"""Paired removal and send evidence at the exact final prompt position."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.cale import causal_factor_report as factor
from experiments.cale import causal_gate_report as gate
from experiments.cale import causal_heads_report as h
from experiments.cale import causal_place_report as place
from experiments.cale import causal_relay as p
from experiments.cale import lab_plan
from experiments.cale.causal_stats import check, correct

FROZEN = "7ea2020f4a1e3ab3122105ac80a8b6ca9f799d707cc8d916826e230b942f9346"


def adjusted(x):
    d = factor.stats(x)
    rng = np.random.default_rng(p.SEED)
    samples = np.mean(
        [rng.choice(a, size=(10000, len(a))).mean(1) for a in np.split(x.mean(1), 2)], 0
    )
    lo, hi = np.quantile(samples, [0.005, 0.995])
    d["ci99"] = [float(lo), float(x.mean()), float(hi)]
    d["passes"] = d["passes"] and bool(lo > 0)
    return d


def analyze(m, valid, both, groups=p.GROUPS):
    y = m["transfer"] - m["base"]
    raw = factor.stats(y)
    control = factor.stats(y - np.abs(m["scaled"] - m["base"]))
    eligible = valid and raw["passes"] and control["passes"]
    results = {}
    for group in groups:
        alone = m["only_" + group] - m["base"]
        lost = m["transfer"] - m["except_" + group]
        a, b = adjusted(alone), adjusted(lost)
        ok = eligible and a["passes"] and b["passes"]
        results[group] = {
            "only": a,
            "loss": b,
            "interaction": factor.stats(lost - alone),
            "passes": ok,
            "majority": ok and bool(min(a["ci"][1], b["ci"][1]) >= 0.5 * raw["ci"][1]),
            "both_correct": [
                float(v[both].mean()) if both.any() else None for v in (alone, lost)
            ],
        }
    return {
        "eligible": eligible,
        "transfer": raw,
        "control": control,
        "groups": results,
        "n_pairs": int(both.sum() // 2),
    }


def report(out, experiment=p, protocol=FROZEN):
    check(
        experiment.GROUPS == p.GROUPS
        and experiment.ARMS == p.ARMS
        and experiment.FORMS == p.FORMS,
        "incompatible design",
    )
    rows, scores = gate.read_trials(out, experiment, protocol)
    check(
        scores["base"] == scores["stop"] and scores["transfer"] == scores["restore"],
        "response trajectory mismatch",
    )
    r = {
        "rules": protocol,
        "scores": lab_plan.digest(scores),
        "worst": place.diagnose(out),
    }
    for g in ("ko", "en"):
        native = {}
        for f in p.FORMS:
            fm, fc = h.measures([x for x in rows if x["form"] == f], scores, g)
            n = fc["base"]["correct"]
            adv = float(-fm["base"].mean())
            native[f] = {"correct": n, "advantage": adv, "eligible": n > 24 and adv > 0}
        m, c = h.measures(rows, scores, g)
        batch = [x for x in rows if x["lang"] == g]
        hit = correct(batch, {x["id"]: scores["base"][x["id"]] for x in batch}).reshape(
            48, 4, 2
        )
        r[g] = analyze(
            m, all(t["eligible"] for t in native.values()), hit.all(2).repeat(2, axis=1)
        ) | {"native": native, "counts": c}
    for test in ("passes", "majority"):
        r[test] = [
            k for k in p.GROUPS if all(r[g]["groups"][k][test] for g in ("ko", "en"))
        ]
    return r


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "out", type=Path, nargs="?", default=Path(__file__).with_name(p.NAME)
    )
    print(json.dumps(report(parser.parse_args().out), indent=2))
