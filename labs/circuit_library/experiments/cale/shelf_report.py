"""255. Recount label selection, answer verification, transfer and interference."""

import json
import math

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import shelf_plan as p
from experiments.cale.causal_stats import check

ARMS = p.STEMS + p.TAILS
METRICS = ("choice", "verify")
ADJUST = 180


def collect(root):
    paths = {}
    manifest = p.kit(p.ROOT)
    table = {k: np.full((2880, 6), np.nan) for k in ARMS}
    inputs = preflight.read(p.ROOT / "shelf-inputs.json")
    for job in range(3):
        check(inputs[job]["rules"] == lab_plan.digest(p.RULES), "study rules")
        for wave in range(3):
            path = f"shelf-255/scores-{job}-{wave}.json"
            obj = preflight.read(root / path)
            paths[path] = lab_plan.digest(obj)
            check(
                obj["input"] == lab_plan.digest(inputs[job])
                and obj["kit"] == lab_plan.digest(manifest)
                and obj["job"] == job
                and obj["wave"] == wave
                and obj["layers_recovered"] == 40,
                "shard",
            )
            arms = obj["scores"]
            check(
                set(arms) == set(ARMS)
                and len(arms["clean"]) == 320
                and arms["reload"] == arms["clean"],
                "trajectory",
            )
            for k, v in arms.items():
                check(v.keys() == arms["clean"].keys(), "prompt identity")
                for key, z in v.items():
                    i = int(key)
                    check(
                        0 <= i < 2880
                        and i // 3 % 3 == job
                        and len(z) == 6
                        and np.isfinite(z).all()
                        and np.isnan(table[k][i]).all(),
                        "score",
                    )
                    table[k][i] = z
    check(all(np.isfinite(x).all() for x in table.values()), "missing records")
    return {k: x.reshape(10, 96, 3, 6) for k, x in table.items()}, paths


def outcomes(x, y):
    check(x.shape == (96, 3, 6) and y.shape == (96,), "domain")
    label = x[:, 0, :4]
    gap = label[np.arange(len(y)), y] - np.where(
        np.arange(4) == y[:, None], -np.inf, label
    ).max(1)
    yes = x[:, 1:, 4] - x[:, 1:, 5]
    return {
        "choice": gap,
        "verify": yes[:, 0] - yes[:, 1],
        "both": (yes[:, 0] > 0) & (yes[:, 1] < 0),
        "accept": yes[:, 0] > 0,
        "reject": yes[:, 1] < 0,
    }


def describe(obs):
    r = {}
    for k, a in obs.items():
        halves = (a > 0).reshape(2, 48).sum(1)
        r[k] = {"wins": int(halves.sum()), "halves": halves.tolist()}
        if k in METRICS:
            r[k].update(gap=round(float(a.mean()), 7), ties=int((a == 0).sum()))
    return r


def contrast(a, b, paired):
    losses = (a > 0).astype(int) - (b > 0).astype(int)
    clusters = losses.reshape(-1, 2).sum(1) if paired else losses
    plus, minus = int((clusters > 0).sum()), int((clusters < 0).sum())
    n = plus + minus
    prob = sum(math.comb(n, k) for k in range(plus, n + 1)) / 2**n
    wins = losses.reshape(2, 48).sum(1)
    gap = (a - b).reshape(2, 48).mean(1)
    return {
        "wins": int(wins.sum()),
        "halves": wins.tolist(),
        "gap_loss": round(float(gap.mean()), 7),
        "gap_halves": gap.round(7).tolist(),
        "discordant": [plus, minus],
        "one_sided": prob,
        "pass": bool(prob * ADJUST < 0.025 and min(wins) > 0 and min(gap) > 0),
    }


def domain(name, arms, y):
    obs = {k: outcomes(z, y) for k, z in arms.items()}
    records = {k: describe(v) for k, v in obs.items()}
    tests = {}
    for candidate in (*p.MASKS, "readout"):
        primary = (
            candidate + ".candidate" if candidate != "readout" else "readout.erase"
        )
        controls = (
            [candidate + ".control"]
            if candidate != "readout"
            else ["readout.sham1", "readout.sham2"]
        )
        tests[candidate] = {}
        for key in METRICS:
            eligible = min(records["clean"][key]["halves"]) >= 29
            results = {
                k: contrast(obs[k][key], obs[primary][key], name == "capital")
                for k in ["clean", *controls]
            }
            tests[candidate][key] = {
                "eligible": eligible,
                "contrasts": results,
                "signal": eligible and all(x["pass"] for x in results.values()),
            }
    interference = {}
    for metric in METRICS:
        interference[metric] = {}
        for field in ("wins", "gap"):

            def loss(k, field=field, metric=metric):
                return records["clean"][metric][field] - records[k][metric][field]

            union = loss("union.candidate")
            single = sum(loss(g + ".candidate") for g in p.MASKS)
            interference[metric][field] = {
                "union_minus_sum": round(union - single, 6),
                "combined_minus_parts": round(
                    loss("union.readout") - union - loss("readout.erase"), 6
                ),
            }
    return {"arms": records, "tests": tests, "interaction": interference}


def main(root):
    data, hashes = collect(root)
    y = np.array([r["gold"] for r in p.panel()]).reshape(10, 96)
    results = {
        name: domain(name, {k: z[j] for k, z in data.items()}, y[j])
        for j, name in enumerate(p.TASKS)
    }
    check(
        sum(
            len(m["contrasts"])
            for r in results.values()
            for candidate in r["tests"].values()
            for m in candidate.values()
        )
        == ADJUST,
        "contrast count",
    )
    return {
        "hashes": hashes,
        "rules": lab_plan.digest(p.RULES),
        "kit": p.KIT,
        "tests": ADJUST,
        "questions": 960,
        "prompts": 2880,
        "signals": {
            c: {
                m: [k for k, v in results.items() if v["tests"][c][m]["signal"]]
                for m in METRICS
            }
            for c in (*p.MASKS, "readout")
        },
        "domains": results,
    }


if __name__ == "__main__":
    print(json.dumps(main(p.ROOT), allow_nan=False, indent=2))
