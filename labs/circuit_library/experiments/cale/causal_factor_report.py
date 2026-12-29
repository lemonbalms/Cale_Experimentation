"""Average the four causal contrasts per donor factor before resampling lists."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.cale import causal_factor as p
from experiments.cale import causal_gate_report as gate
from experiments.cale import causal_heads_report as h
from experiments.cale import causal_place_report as place
from experiments.cale import causal_weight_report as wr
from experiments.cale import lab_plan
from experiments.cale.causal_stats import check, correct

FROZEN = "ea065a69503471be5856fcbf8fb8f87b3c0b219e83566cbe7c26716324038e33"


def stats(x):
    check(x.shape == (48, 8) and np.isfinite(x).all(), "incomplete list grid")
    cells = x.reshape(48, 4, 2)
    pair = cells.mean(1)
    result = wr.paired(pair)
    result["ranks"] = pair.mean(0).tolist()
    result["forms"] = dict(zip(p.FORMS, cells.mean((0, 2)).tolist(), strict=True))
    result["passes"] = (
        min(
            [
                result["ci"][0],
                *result["panels"],
                *result["ranks"],
                *result["forms"].values(),
            ]
        )
        > 0
    )
    return result


def marginal(m, factors):
    cells = [m["base"], *(m[f"f{i}"] for i in range(1, 8))]
    out = {}
    for bit, name in enumerate(factors):
        key = 1 << bit
        out[name] = np.mean(
            [cells[i | key] - cells[i] for i in range(8) if not i & key], axis=0
        )
    return out


def decide(m, factors, native, both):
    eligible = all(x["eligible"] for x in native.values())
    effects = {
        k: x - m["base"] for k, x in m.items() if k not in ("base", "noop", "restore")
    }
    effects.update(
        control=effects["f7"] - np.abs(effects["scaled"]),
        removal=effects["window"] - effects["without"],
    )
    estimates = {k: stats(v) for k, v in effects.items()}
    local = eligible and estimates["f7"]["passes"] and estimates["control"]["passes"]
    path = eligible and estimates["window"]["passes"] and estimates["removal"]["passes"]
    tests = {}
    winner = "unresolved"
    axes = marginal(m, factors)
    for k, v in axes.items():
        absolute = {
            key: stats(v - np.abs(val)) for key, val in axes.items() if key != k
        }
        signed = {key: stats(v - val) for key, val in axes.items() if key != k}
        raw = stats(v)
        tests[k] = {"raw": raw, "absolute": absolute, "signed": signed}
        if local and raw["passes"] and all(t["passes"] for t in absolute.values()):
            check(winner == "unresolved", "multiple winners")
            winner = k
    return {
        "native": native,
        "local": local,
        "path": path,
        "winner": winner,
        "effects": estimates,
        "axes": tests,
        "both_correct": {
            "n_pairs": int(both.sum() // 2),
            "means": {
                k: float(v[both].mean()) if both.any() else None
                for k, v in (effects | axes).items()
            },
        },
    }


def report(out, experiment=p, protocol=FROZEN):
    rows, scores = gate.read_trials(out, experiment, protocol)
    check(scores["restore"] == scores["window"], "failed window replay")
    r = {
        "rules": protocol,
        "scores": lab_plan.digest(scores),
        "worst": place.diagnose(out),
    }
    for lang in ("ko", "en"):
        native = {}
        for f in p.FORMS:
            fm, fc = h.measures([a for a in rows if a["form"] == f], scores, lang)
            n = fc["base"]["correct"]
            pref = float(-fm["base"].mean())
            native[f] = {
                "correct": n,
                "advantage": pref,
                "eligible": n > 24 and pref > 0,
            }
        batch = [a for a in rows if a["lang"] == lang]
        hit = correct(batch, {x["id"]: scores["base"][x["id"]] for x in batch}).reshape(
            48, 4, 2
        )
        both = hit.all(2).repeat(2, axis=1)
        m, c = h.measures(rows, scores, lang)
        r[lang] = decide(m, experiment.FACTORS, native, both) | {"counts": c}
    for k in ("local", "path"):
        r[k] = r["ko"][k] and r["en"][k]
    r["winner"] = (
        r["ko"]["winner"] if r["ko"]["winner"] == r["en"]["winner"] else "unresolved"
    )
    return r


def main(experiment, protocol):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "out", type=Path, nargs="?", default=Path(__file__).with_name(experiment.NAME)
    )
    print(json.dumps(report(parser.parse_args().out, experiment, protocol), indent=2))


if __name__ == "__main__":
    main(p, FROZEN)
