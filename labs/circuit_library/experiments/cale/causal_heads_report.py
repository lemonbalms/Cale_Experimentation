"""Head-level discovery, assignment of disjoint controls, and held-out tests."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.cale import causal_heads as p
from experiments.cale import full, lab_plan, preflight
from experiments.cale.causal_layout_report import take
from experiments.cale.causal_stats import check, correct

FROZEN = "0653610e9c512c2e74212f85ef74bea07c133e6287851228bda8cd3f2d54faec"


def read(out, phase, lock):
    check(
        preflight.read(out / "rules.json") == p.contract()
        and lab_plan.digest(p.contract()) == FROZEN,
        "protocol drift",
    )
    rows = p.scored(phase)
    groups = p.interventions(lock)
    scores = {k: {} for k in p.arms(groups)}
    logs = {}
    for shard in p.order.SHARDS:
        part = [r for r in rows if r["block"] % 3 == int(shard)]
        d = preflight.read(out / f"{phase}-{shard}.json")
        check(
            d["rows"] == lab_plan.digest(part)
            and d["rules"] == FROZEN
            and d["lock"] == lab_plan.digest(lock),
            "changed trial",
        )
        check(d["groups"] == groups and set(scores) == set(d["scores"]), "changed arms")
        check(d["scores"]["base"] == d["scores"]["noop"], "no-op changed")
        required = {r["id"] for r in part if r["u"] == r["k"] == 1}
        check(set(d["logs"]) == required, "missing reconstruction")
        for name, log in d["logs"].items():
            check(0 <= log["error"] < 1e-5, "reconstruction error")
            signals = np.asarray([log["power"], log["movement"]])
            check(
                signals.shape == (2, p.HEADS)
                and np.isfinite(signals).all()
                and signals.min() > 0,
                "bad measurements",
            )
            if lock is not None:
                for action in ("hold", "send"):
                    scale = np.asarray(log[action + "_scale"])
                    check(
                        0 <= log[action + "_err"] < 0.05
                        and scale.shape == (4,)
                        and np.isfinite(scale).all()
                        and scale.min() > 0,
                        "bad norm",
                    )
            logs[name] = log
        for k, v in d["scores"].items():
            correct(part, v)
            scores[k].update(v)
    return rows, scores, logs


def measures(rows, scores, lang):
    batch = [r for r in rows if r["lang"] == lang]
    n = len({r["block"] for r in batch})
    gold = np.array([r["gold"] for r in batch]).reshape(n, -1)
    alt = gold[:, np.arange(gold.shape[1]) ^ 1]
    check((alt != gold).all(), "unpaired gold")
    m = {}
    counts = {}
    for k, v in scores.items():
        z = np.array([v[r["id"]] for r in batch], float).reshape(*gold.shape, 4)
        m[k] = take(z, alt) - take(z, gold)
        counts[k] = {
            "correct": int((z.argmax(2) == gold).sum()),
            "opposite": int((z.argmax(2) == alt).sum()),
        }
    return m, counts


def effect(m, verb, g):
    return (
        m["question"] - m["hold-" + g] if verb == "hold" else m["send-" + g] - m["base"]
    )


def match(chosen, features):
    """Minimum-cost disjoint matching. Each extra head can be assigned once."""
    f = np.asarray(features, dtype=float)
    check(f.ndim == 2 and np.isfinite(f).all() and f.min() > 0, "invalid features")
    check(
        0 < len(chosen) <= len(f) // 2
        and len(set(chosen)) == len(chosen)
        and set(chosen) <= set(range(len(f))),
        "bad selection",
    )
    distances = np.square(np.log(f[chosen, None, :] / f[None, :, :])).sum(2)
    best = {0: (0.0, (-1,) * len(chosen))}
    for h in range(len(f)):
        if h in chosen:
            continue
        for mask, (cost, vec) in list(best.items()):
            for j in range(len(chosen)):
                bit = 1 << j
                if not mask & bit:
                    value = (
                        cost + float(distances[j, h]),
                        vec[:j] + (h,) + vec[j + 1 :],
                    )
                    if mask | bit not in best or value < best[mask | bit]:
                        best[mask | bit] = value
    return list(best[(1 << len(chosen)) - 1][1])


def discover(out):
    rows, scores, logs = read(out, "fit", None)
    data = {g: measures(rows, scores, g)[0] for g in p.order.LANGS}
    effects = [
        {
            f"{g}_{v}": float(effect(m, v, str(j)).mean())
            for g, m in data.items()
            for v in ("hold", "send")
        }
        for j in range(p.HEADS)
    ]
    rank = sorted(range(p.HEADS), key=lambda j: -min(effects[j].values()))
    chosen = rank[: p.BUDGET]
    features = np.sqrt(
        np.array([[r["power"], r["movement"]] for r in logs.values()]).mean(0).T
    )
    ctrl = match(chosen, features)
    return {
        "rules": FROZEN,
        "scores": lab_plan.digest(scores),
        "diagnostics": lab_plan.digest(logs),
        "max_reconstruction_error": max(r["error"] for r in logs.values()),
        "chosen": chosen,
        "control": ctrl,
        "ranking": rank,
        "features": features.tolist(),
        "balance": (features[chosen] / features[ctrl]).tolist(),
        "changes": effects,
    }


def paired(x):
    check(x.shape == (48, 4) and np.isfinite(x).all(), "bad paired trial")
    rng = np.random.default_rng(p.SEED)
    panels = np.split(x.mean(1), 2)
    draws = np.mean([rng.choice(a, size=(10000, len(a))).mean(1) for a in panels], 0)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    means = [float(y.mean()) for y in panels]
    directions = x.reshape(48, 2, 2).mean((0, 1))
    return {
        "ci": [float(lo), float(x.mean()), float(hi)],
        "panels": means,
        "directions": directions.tolist(),
        "above_zero": bool(lo > 0),
        "positive": bool(min(means) > 0 and min(directions) > 0),
    }


def evaluate(m, groups):
    native = paired(-m["base"] - m["base"][:, [1, 0, 3, 2]])
    result = {
        "native": native,
        "question": paired(m["question"] - m["base"]),
        "ignored_abs": float(np.abs(m["ignored"] - m["base"]).mean()),
    }
    for v in ("hold", "send"):
        changes = {k: effect(m, v, k) for k in groups}
        summaries = {k: paired(x) for k, x in changes.items()}
        chosen = changes["chosen"]
        checks = {
            "full_vs_ignored": paired(
                changes["all"] - np.abs(m["ignored"] - m["base"])
            ),
            "vs_control": paired(chosen - changes["control"]),
            "vs_normalized": paired(chosen - changes["normalized"]),
            "vs_remainder": paired(chosen - changes["rest"]),
        }
        half = paired(chosen - 0.5 * changes["all"])
        passed = (
            native["ci"][1] > 0
            and checks["full_vs_ignored"]["above_zero"]
            and summaries["chosen"]["positive"]
            and all(checks[k]["above_zero"] for k in ("vs_control", "vs_normalized"))
        )
        result[v] = {
            "effects": summaries,
            **checks,
            "detectable": passed,
            "compact": passed and min(half["panels"]) >= 0,
            "minus_half_all": half["panels"],
        }
    return result


def confirm(out):
    lock = preflight.read(out / "selection.json")
    check(lock == discover(out), "selection drift")
    rows, scores, logs = read(out, "test", lock)
    scales = [
        s for d in logs.values() for v in ("hold", "send") for s in d[v + "_scale"]
    ]
    result = {
        "lock": lab_plan.digest(lock),
        "scores": lab_plan.digest(scores),
        "diagnostics": lab_plan.digest(logs),
        "max_reconstruction_error": max(r["error"] for r in logs.values()),
        "max_norm_error": max(
            r[v + "_err"] for r in logs.values() for v in ("hold", "send")
        ),
        "control_scale": [float(v) for v in np.quantile(scales, [0, 0.5, 1])],
    }
    for lang in p.order.LANGS:
        m, counts = measures(rows, scores, lang)
        result[lang] = {"counts": counts, **evaluate(m, p.interventions(lock))}
    for k in ("detectable", "compact"):
        result[k] = all(
            result[g][v][k] for g in p.order.LANGS for v in ("hold", "send")
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("select", "confirm"))
    parser.add_argument(
        "out", nargs="?", type=Path, default=Path(__file__).with_name(p.NAME)
    )
    args = parser.parse_args()
    if args.action == "select":
        path = args.out / "selection.json"
        check(not path.exists(), "selection exists")
        lock = discover(args.out)
        full.dump(path, lock)
        print(lock["chosen"], lock["control"], lab_plan.digest(lock))
    else:
        print(json.dumps(confirm(args.out), indent=2))
