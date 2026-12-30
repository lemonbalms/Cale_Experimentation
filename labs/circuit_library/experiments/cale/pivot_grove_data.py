"""Validate compact logits, route evidence and paired stem alignment."""

import numpy as np

from experiments.cale import pivot_elm_data as old
from experiments.cale import pivot_grove as p
from experiments.cale.causal_stats import check

r = old.r
numbers = old.d.values


def validate(v, i):
    check(
        set(v) == {"scores", "turns", "projected", "routes", "removal", "cross"}
        and tuple(v["scores"]) == p.ARMS
        and tuple(v["turns"])
        == tuple(v["projected"])
        == tuple(v["removal"])
        == p.LEVELS
        and tuple(v["routes"]) == (p.NATIVE, *p.SOURCES)
        and tuple(v["cross"]) == p.SOURCES,
        "schema",
    )
    for score in v["scores"].values():
        r.base.r.screen.validate(score)
    for level in p.LEVELS:
        x = r.validate_gram(v["turns"][level], (64,))
        t = numbers(v["projected"][level], (64,))
        check((t**2 <= x[:, 0, 0] + 1e-7).all(), "projection")
        check(tuple(v["removal"][level]) == tuple(p.BLOCKS), "control inventory")
        for gram in v["removal"][level].values():
            r.validate_gram(gram, (64,))
    for route in v["routes"].values():
        ids = numbers(route["ids"], (64, 8), True)
        weights = numbers(route["weight"], (64, 8), True)
        check(
            (ids < 256).all()
            and (ids.astype(int) == ids).all()
            and (np.diff(np.sort(ids, axis=1)) > 0).all()
            and (weights.sum(1) > 0).all(),
            "expert routes",
        )
    for k, cross in v["cross"].items():
        check(tuple(cross) == p.arms(k), "intervention coverage")
        raw = numbers(list(cross.values()), (len(cross), 2, 64, 7))
        ids = raw[..., 3:5]
        check(
            (ids >= 0).all()
            and (ids == ids.astype(int)).all()
            and (ids[..., 0] != ids[..., 1]).all()
            and (raw[..., 5] >= raw[..., 6]).all(),
            "top candidates",
        )


def load(root):
    jobs, meta = old.d.intake.load(root, p, "grove", 433, validate)
    return jobs, {"spec": p.spec(), **meta}


def route(a, b):
    def expand(row):
        ids, weight = row
        y = np.zeros((96, 2, 256))
        np.put_along_axis(y, ids, weight, axis=-1)
        return y

    left, right = a[0], b[0]
    missing = (~(left[..., None] == right[..., None, :]).any(-1)).sum(-1)
    return {
        "replaced": missing.mean(0).tolist(),
        "same_set": (missing == 0).sum(0).tolist(),
        "weight_l1": abs(expand(a) - expand(b)).sum(-1).mean(0).tolist(),
    }


def decode(x, labels, first):
    # x has shape (96 stems, 2 endings, [optional intervention axes], 7 fields).
    tokens = labels.reshape(96, 2, *([1] * (x.ndim - 3)), 3)
    for j in (0, 1):
        check(
            (
                np.where(
                    tokens == x[..., 3 + j : 4 + j],
                    x[..., 5 + j : 6 + j] == x[..., :3],
                    x[..., 5:6] >= x[..., :3],
                )
            ).all(),
            "top logit",
        )
    check(((tokens == x[..., 3:4]) | (x[..., :3] <= x[..., 6:7])).all(), "runner up")
    strict = x[..., 5] > x[..., 6]
    win = np.where(strict, x[..., 3], -1)
    target = (
        tokens[..., 2]
        if first
        else np.stack((tokens[:, 0, ..., 0], tokens[:, 1, ..., 1]), axis=1)
    )
    gap = (x[..., 0] - x[..., 1]) * np.array([1, -1]).reshape(
        (1, 2) + ((1,) * (x.ndim - 3))
    )
    answer = (
        x[..., 2] if first else np.stack((x[:, 0, ..., 0], x[:, 1, ..., 1]), axis=1)
    )
    lead = answer - np.where(x[..., 3] == target, x[..., 6], x[..., 5])
    check(np.array_equal(win == target, lead > 0), "strict choice")
    return {"gap": gap, "lead": lead, "win": win, "correct": win == target}


def align(jobs, i):
    group = i // 8
    panel = p.PANELS[group]
    pairs = p.pairs()[96 * group : 96 * (group + 1)]
    flipped = [a[-1] != panel[0] for a, _ in pairs]
    left, right = [ord(ch) - 33 for ch in panel]
    labels = np.array([[[left, right, ord(x[0]) - 33]] * 2 for x, _ in pairs])
    rows = [job[i] for job in jobs]

    def col(fn):
        def extract(row):
            x = np.asarray(fn(row))
            return x.reshape(32, 2, *x.shape[1:])

        a = r.base.order([extract(row) for row in rows])
        a[flipped] = a[flipped, ::-1]
        return a

    def full(k):
        letters = col(lambda v: v["scores"][k]["letters"])
        compact = np.take_along_axis(letters, labels - 32, axis=2)
        return np.concatenate(
            [
                compact,
                col(lambda v: v["scores"][k]["top"]),
                col(lambda v: v["scores"][k]["values"]),
            ],
            axis=2,
        )

    native = decode(full(p.NATIVE), labels, not i % 2)

    def routed(k):
        return tuple(col(lambda v, f=f: v["routes"][k][f]) for f in ("ids", "weight"))

    base = routed(p.NATIVE)
    controls = {}
    for k in p.LEVELS:
        gram = col(lambda v, k=k: v["turns"][k])
        proj = col(lambda v, k=k: v["projected"][k])
        controls[k] = {
            "input": old.geometry(gram, proj, k),
            "remove": {
                name: r.turns(col(lambda v, k=k, name=name: v["removal"][k][name]))
                for name in p.BLOCKS
            },
            "route": route(base, routed(k)),
        }
    arms = {}
    for k in p.SOURCES:

        def scores(v, k=k):
            return np.asarray(list(v["cross"][k].values())).transpose(2, 0, 1, 3)

        a = col(scores)
        check(np.array_equal(a[:, :, 15, 1], full(k)), "full reopening")
        raw = decode(a, labels, not i % 2)
        raw["T"] = native["correct"][:, :, None, None] & (
            raw["win"] == np.array([right, left])[None, :, None, None]
        )
        raw["C"] = native["correct"][:, :, None, None] & raw["correct"]
        arms[k] = {}
        for idx, key in enumerate(p.arms(k)):
            arms[k][key] = [
                {name: y[:, :, idx, j] for name, y in raw.items()} for j in (0, 1)
            ]
    return {
        "native": native,
        "eligibility": r.base.cube.prev.prev.eligibility(native),
        "controls": controls,
        "arms": arms,
    }
