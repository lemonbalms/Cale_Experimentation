"""Validate all replays, then align X/Y and first/last by original stem."""

import numpy as np

from experiments.cale import pivot_grove_data as d
from experiments.cale import pivot_hazel as p
from experiments.cale import preflight
from experiments.cale.causal_stats import check

r, numbers, decode = d.r, d.numbers, d.decode


def validate(v, i):
    check(
        set(v)
        == {
            "scores",
            "cross",
            "rotations",
            "turns",
            "projected",
            "calibration",
            "restored",
        }
        and tuple(v["scores"]) == p.ARMS
        and tuple(v["turns"])
        == tuple(v["projected"])
        == tuple(v["rotations"])
        == p.LEVELS
        and tuple(v["cross"]) == (p.NATIVE, *p.SOURCES)
        and v["calibration"] == p.CALIBRATION,
        "channel record",
    )
    for value in v["scores"].values():
        r.base.r.screen.validate(value)
    for key in p.LEVELS:
        x = r.validate_gram(v["turns"][key], (64,))
        t = numbers(v["projected"][key], (64,))
        check(
            (t**2 <= x[:, 0, 0] + 1e-7).all()
            and tuple(v["rotations"][key]) == (*p.ROTATE, "scaled"),
            "axes",
        )
        for gram in v["rotations"][key].values():
            r.validate_gram(gram, (64,))
        check(
            np.array_equal(
                np.array(v["rotations"][key]["scaled"])[:, 0, 0],
                np.array(v["rotations"][key]["dropT1"])[:, 0, 0],
            ),
            "same 404 loss",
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
    weights, groups = p.selection(root)
    jobs, meta = d.old.d.intake.load(root, p, "hazel", 437, validate)
    fit = preflight.read(root / "pivot-spruce.json")
    check(
        not set(fit["tokens"]).intersection(meta["tokens"])
        and all(v["restored"] == weights["down_proj"] for job in jobs for v in job),
        "separate sample and restoration",
    )
    meta["hashes"]["pivot-spruce.json"] = p.CALIBRATION
    return jobs, {
        **meta,
        "spec": p.spec(),
        "sets": groups,
        "restored": weights["down_proj"],
    }


def scale_stats(grams):
    def lengths(x):
        z = np.sqrt(np.diagonal(x, axis1=-2, axis2=-1))
        good = (z > 0).all(-1)
        error = np.abs(
            np.divide(
                z[..., 1:],
                z[..., :1],
                out=np.zeros_like(z[..., 1:]),
                where=z[..., :1] > 0,
            )
            - 1
        ).max(-1)
        return {
            "zero": int((~good).sum()),
            "miss": int((~good | (error > 0.05)).sum()),
            "total": int(good.size),
            "worst": float(error.max()),
        }

    return {
        "group": lengths(grams.reshape(32, 3, 2, 3, 3).sum(0)),
        "individual": lengths(grams),
    }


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

    controls = {}
    for k in p.LEVELS:
        controls[k] = {
            "scaled": scale_stats(col(lambda v, k=k: v["rotations"][k]["scaled"])),
            "input": d.old.geometry(
                col(lambda v, k=k: v["turns"][k]),
                col(lambda v, k=k: v["projected"][k]),
                k,
            ),
            "remove": {
                name: r.turns(col(lambda v, k=k, name=name: v["rotations"][k][name]))
                for name in p.ROTATE
            },
        }
    arms = {}
    for k in (p.NATIVE, *p.SOURCES):

        def scores(v, k=k):
            return np.asarray(list(v["cross"][k].values())).transpose(2, 0, 1, 3)

        a = col(scores)
        check(np.array_equal(a[:, :, 0, 1], full(k)), "full reopening")
        if k == p.NATIVE:
            check(np.array_equal(a[:, :, 0, 0], full(k)), "native held")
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
