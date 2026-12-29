"""Verify pairing, per-format specificity, and candidate-by-digit contrasts."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.cale import causal_gate_report as gate
from experiments.cale import causal_heads_report as h
from experiments.cale import causal_place as p
from experiments.cale import causal_weight_report as wr
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check, correct

FROZEN = "dbc83cd90b996860416003748c5c4eeee4316051d3e3564eff38199e02ca0693"


def stats(x):
    check(x.shape == (48, 2) and np.isfinite(x).all(), "not paired")
    d = wr.paired(x)
    d["ranks"] = x.mean(0).tolist()
    d["pass"] = min([d["ci"][0], *d["panels"], *d["ranks"]]) > 0
    return d


def diagnose(out):
    errors = []
    for shard in p.weight.order.SHARDS:
        part = preflight.read(out / f"part-{shard}.json")
        records = part["diagnostics"]
        check(len(records) * 8 == len(part["scores"]["base"]), "missing diagnostics")
        for r in records:
            for key in ("target", "other", "error"):
                vals = np.asarray(r[key])
                check(vals.shape == (8,) and np.isfinite(vals).all(), "bad norms")
                if key == "error":
                    check(vals.min() >= 0 and vals.max() < 0.03, "unmatched norms")
                    errors.extend(r[key])
                else:
                    check(vals.min() > 0, "zero readout")
    return max(errors)


def analyze(m, counts, both, width):
    check(np.array_equal(m["restore"], m["all_digits"]), "restoration failed")
    if width == 2:
        check(
            all(
                np.array_equal(m[k], m["base"]) for k in ("pair_middle", "other_middle")
            ),
            "unexpected middle digit",
        )
    adv = float(-m["base"].mean())
    eligible = adv > 0 and counts["base"]["correct"] > 24
    y = {k: v - m["base"] for k, v in m.items() if k not in ("base", "noop", "restore")}
    last = y["pair_last"]
    contrasts = {
        "remove": y["all_digits"] - y["without"],
        "membership": last - y["other_last"],
        "matched": last - y["scaled"],
        "first": last - y["pair_first"],
        "middle": last - y["pair_middle"],
    }
    contrasts["interaction"] = contrasts["first"] - (y["other_last"] - y["other_first"])
    effects = {k: stats(v) for k, v in y.items()}
    tests = {k: stats(v) for k, v in contrasts.items()}
    need = ["remove", "membership", "matched", "first"]
    if width == 3:
        need.append("middle")
    valid = (
        eligible
        and all(effects[x]["pass"] for x in ("all_digits", "pair_last"))
        and all(tests[x]["pass"] for x in need)
    )
    return {
        "advantage": adv,
        "eligible": eligible,
        "counts": counts,
        "effects": effects,
        "tests": tests,
        "pass": valid,
        "interaction": eligible and tests["interaction"]["pass"],
        "both_correct": {
            "n": int(both.sum()),
            "means": {
                k: float(v[both].mean()) if both.any() else None
                for k, v in (y | contrasts).items()
            },
        },
    }


def report(out, experiment=p, protocol=FROZEN):
    rows, scores = gate.read_trials(out, experiment, protocol)
    check(scores["restore"] == scores["all_digits"], "bad digit replay")
    r = {"rules": protocol, "scores": lab_plan.digest(scores), "worst": diagnose(out)}
    for g in ("ko", "en"):
        r[g] = {}
        for form in experiment.FORMS:
            items = [x for x in rows if x["lang"] == g and x["form"] == form]
            m, c = h.measures(items, scores, g)
            both = (
                correct(items, {a["id"]: scores["base"][a["id"]] for a in items})
                .reshape(48, 2)
                .all(1)
            )
            width = sum(ch.isdigit() for ch in items[0]["options"][0])
            if "." not in items[0]["options"][0]:
                check(
                    all(
                        scores["point"][x["id"]] == scores["base"][x["id"]]
                        for x in items
                    ),
                    "unexpected decimal",
                )
            r[g][form] = analyze(m, c, both, width)
    for key in ("pass", "interaction"):
        r[key] = {f: all(r[g][f][key] for g in ("ko", "en")) for f in experiment.FORMS}
    if experiment is p:
        r["end_over_units"] = all(r["pass"][k] for k in ("xy.z", "x.yz"))
    return r


def main(experiment, protocol):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "out", type=Path, nargs="?", default=Path(__file__).with_name(experiment.NAME)
    )
    print(json.dumps(report(parser.parse_args().out, experiment, protocol), indent=2))


if __name__ == "__main__":
    main(p, FROZEN)
