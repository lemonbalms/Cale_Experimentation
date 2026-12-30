"""Rank single-channel effects and freeze controls using only the archived panel."""

import json
import math

import numpy as np

from experiments.cale import pivot_grove_data as d
from experiments.cale import pivot_spruce as p
from experiments.cale import preflight
from experiments.cale.causal_stats import check


def validate(row, i):
    keys = {"scores"}
    if i in p.SCAN:
        keys.update(("weights", "norm", "native", "changed", "full", "clamped"))
        check(
            set(row["weights"]) == {"gate_proj", "up_proj", "down_proj"}
            and all(len(v) == 64 and int(v, 16) > 0 for v in row["weights"].values()),
            "parameter hashes",
        )
        check((d.numbers(row["norm"], (512,), True) > 0).all(), "projection norm")
        for key in ("native", "changed"):
            d.numbers(row[key], (64, 512))
        d.numbers(row["full"], (64, 2))
        d.numbers(row["clamped"], (512, 64, 2))
    check(set(row) == keys and tuple(row["scores"]) == p.old.ARMS, "screen coverage")
    for v in row["scores"].values():
        d.r.base.r.screen.validate(v)


def select(means, features):
    order = sorted(range(512), key=lambda i: (-means[i], i))
    targets = order[: max(p.SIZES)]
    pool = set(order[len(targets) :])
    controls = []
    cost = []
    for i in targets:

        def discrepancy(j, i=i):
            return sum(
                math.log(max(a, 1e-10) / max(b, 1e-10)) ** 2
                for a, b in zip(features[i], features[j], strict=True)
            )

        j = min(pool, key=lambda j: (discrepancy(j), j))
        controls.append(j)
        cost.append(discrepancy(j))
        pool.remove(j)
    return {"targets": targets, "controls": controls, "cost": cost}


def main(root=p.ROOT):
    intake = d.old.d.intake
    jobs, meta = intake.load(root, p, "spruce", 436, validate)
    intake.shared(root, meta, jobs, p.old, "grove", 433, p.old.ARMS)
    ref = jobs[0][p.SCAN[0]]
    effects = []
    channels = []
    for j, job in enumerate(jobs):
        endings = [w[-1] == "C" for pair in p.pairs()[96 + j : 192 : 3] for w in pair]
        check(len(endings) == 64 and sum(endings) == 32, "C endpoints")
        archived = preflight.read(root / f"pivot-433/grove-{j}.json")["rows"]
        for i in p.SCAN:
            v = job[i]
            full = np.array(v["full"])
            check(
                v["weights"] == ref["weights"]
                and v["norm"] == ref["norm"]
                and np.array_equal(
                    full, np.array(archived[i]["cross"]["core"]["15"][0])[:, :2]
                ),
                "archived anchor",
            )
            loss = full - np.array(v["clamped"])
            effects.append((loss[:, :, 1] - loss[:, :, 0])[:, endings])
            a = np.array(v["native"])[endings]
            channels.append(np.stack((a, np.array(v["changed"])[endings] - a), axis=2))
    x = np.concatenate(effects, axis=1)
    check(x.shape == (512, 384), "complete sample")
    means = x.mean(1)
    rms = np.sqrt(np.mean(np.concatenate(channels, axis=0) ** 2, axis=0))
    features = np.column_stack((ref["norm"], rms)).tolist()
    return dict(
        spec=p.spec(),
        **meta,
        weights=ref["weights"],
        features=features,
        mean=means.tolist(),
        **select(means, features),
    )


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
