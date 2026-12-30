"""Recover ordered paired outcomes and measure realized BF16 control distances."""

import hashlib

import numpy as np

from experiments.cale import pivot_elm as p
from experiments.cale import pivot_flint_data as d
from experiments.cale import preflight
from experiments.cale.causal_stats import check

r = d.r


def validate(v, i):
    if i < 8:
        return d.validate(v, i)
    check(
        set(v) == {"scores", "paths", "turns", "projected"}
        and tuple(v["scores"]) == p.ARMS
        and tuple(v["paths"]) == p.SOURCES
        and tuple(v["turns"]) == tuple(v["projected"]) == p.LEVELS,
        "AC record",
    )
    for item in v["scores"].values():
        r.base.r.screen.validate(item)
    for path in v["paths"].values():
        check(len(path) == 7, "partial masks")
        for item in path:
            r.base.r.screen.validate(item)
    for key in p.LEVELS:
        gram = r.validate_gram(v["turns"][key], (64,))
        u = d.values(v["projected"][key], (64,))
        check((u**2 <= gram[:, 0, 0] + 1e-7).all(), "projection bound")


def load(root):
    jobs, meta = d.intake.load(root, p, "elm", 430, validate)
    path = root / "pivot-cedar.json"
    fit = preflight.read(path)
    check(
        hashlib.sha256(path.read_bytes()).hexdigest() == p.old.CALIBRATION
        and fit["spec"] == p.fit.spec()
        and not set(meta["tokens"]).intersection(fit["tokens"]),
        "frozen inputs",
    )
    stats = jobs[0][0]["geometry"]
    check(
        all(
            v["geometry"] == stats and v["restored"] == fit["head"]
            for j in jobs
            for v in j[:8]
        ),
        "restored head",
    )
    return jobs, {
        **meta,
        "spec": p.spec(),
        "dose": d.geometry(stats)[p.MODE],
        "restored": fit["head"],
    }


def geometry(gram, projection, key):
    stats = r.turns(gram)
    length = np.sqrt(gram[..., 0, 0])
    stats.update(
        length=length.mean(0).tolist(),
        projection=projection.mean(0).tolist(),
        nonpositive=(projection <= 0).sum(0).tolist(),
    )
    valid = stats["group"]["matched"]
    if key != "core":
        target = int(key)
        by_worker = np.sqrt((length.reshape(32, 3, 2) ** 2).mean(0))
        component = projection.reshape(32, 3, 2).mean(0)
        worst = float(
            max(abs(by_worker / target - 1).max(), abs(component / target - 1).max())
        )
        stats.update(
            group_error=worst,
            misses=int(
                (
                    (abs(length / target - 1) > 0.05)
                    | (abs(projection / target - 1) > 0.05)
                ).sum()
            ),
        )
        valid = valid and worst <= 0.05
    stats["valid"] = bool(valid)
    return stats


def outcome(own, opp, gap, win, original, listed):
    # Conditions apply to strict original wins only. Scores use all prompts.
    transfer = original & (win == opp)
    flip = original & (gap < 0)
    kept = original & (win == own)
    tie = original & (win == -1)
    third = original & ~(kept | tie | transfer)
    check(
        (~transfer | flip).all()
        and (kept.astype(int) + tie + transfer + third == original).all(),
        "outcome partition",
    )
    return {
        "T": transfer,
        "flip": flip,
        "kept": kept,
        "tie": tie,
        "listed": third & listed,
        "outside": third & ~listed,
        "blocked": flip & ~transfer,
    }


def align(jobs, i):
    group = i // 8
    check(group in (1, 2), "AC group")
    pairs = p.pairs()[group * 96 : (group + 1) * 96]
    flip = [pair[0][-1] != "A" for pair in pairs]
    rows = [job[i] for job in jobs]
    words = np.array(
        [[[ord(c) - 33 for c in x[:5] + ch] for ch in "AC"] for x, _ in pairs]
    )

    def col(items):
        a = r.base.order([np.reshape(v, (32, 2, *np.shape(v)[1:])) for v in items])
        a[flip] = a[flip, ::-1]
        return a

    def read(items):
        arr = r.base.measure(items, pairs, not i % 2, "AC")
        top = col([v["top"] for v in items])
        scores = col([v["values"] for v in items])
        win = np.where(scores[..., 0] > scores[..., 1], top[..., 0], -1)
        gap = arr["diff"] * [1, -1]
        return {"gap": gap, "win": win, "lead": arr["lead"], "correct": arr["lead"] > 0}

    native = read([v["scores"][p.NATIVE] for v in rows])

    def result(items):
        x = read(items)
        x.update(
            loss=native["gap"] - x["gap"], retained=native["correct"] & x["correct"]
        )
        if i % 2:
            x.update(
                outcome(
                    np.array([32, 34]),
                    np.array([34, 32]),
                    x["gap"],
                    x["win"],
                    native["correct"],
                    (x["win"][..., None] == words).any(-1),
                )
            )
        return x

    arms = {
        k: [
            result(
                [
                    row["scores"][k] if mask == 7 else row["paths"][k][mask]
                    for row in rows
                ]
            )
            for mask in range(8)
        ]
        for k in p.SOURCES
    }
    stats = {
        key: geometry(
            col([v["turns"][key] for v in rows]),
            col([v["projected"][key] for v in rows]),
            key,
        )
        for key in p.LEVELS
    }
    return {
        "native": native,
        "eligibility": r.base.cube.prev.prev.eligibility(native),
        "arms": arms,
        "geometry": stats,
        "full": result([v["scores"][p.FULL] for v in rows]),
    }
