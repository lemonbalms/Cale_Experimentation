"""Verify the archived projection, realized control distances and vocabulary winners."""

import numpy as np

from experiments.cale import pivot_grove_data as d
from experiments.cale import pivot_willow as p
from experiments.cale import preflight
from experiments.cale.causal_stats import check

r, numbers, decode = d.r, d.numbers, d.decode


def validate(v, i):
    check(
        set(v)
        == {
            "scores",
            "cross",
            "turns",
            "projected",
            "rotations",
            "responses",
            "gram",
            "restored",
            "calibration",
        }
        and tuple(v["scores"]) == p.ARMS
        and tuple(v["cross"]) == (p.NATIVE, *p.SOURCES)
        and tuple(v["responses"]) == (p.NATIVE, *p.LEVELS)
        and tuple(v["turns"])
        == tuple(v["projected"])
        == tuple(v["rotations"])
        == p.LEVELS
        and v["calibration"] == p.CALIBRATION,
        "row schema",
    )
    for score in v["scores"].values():
        r.base.r.screen.validate(score)
    for k in p.LEVELS:
        raw = r.validate_gram(v["turns"][k], (64,))
        t = numbers(v["projected"][k], (64,))
        check(
            (t**2 <= raw[:, 0, 0] + 1e-7).all()
            and tuple(v["rotations"][k]) == p.ROTATE,
            "control angles",
        )
        for x in v["rotations"][k].values():
            r.validate_gram(x, (64,))
    for variants in v["responses"].values():
        check(tuple(variants) == ("original", *p.MODES), "row interventions")
        for values in variants.values():
            z = numbers(values, (64, 4))
            gate, up, act, mid = z.T
            check(
                np.allclose(gate / (1 + np.exp(-gate)), act, rtol=0.005, atol=1e-8)
                and np.allclose(act * up, mid, rtol=0.005, atol=1e-8),
                "nonlinearity",
            )
    for k, cross in v["cross"].items():
        check(tuple(cross) == p.arms(k), "intervention coverage")
        raw = numbers(list(cross.values()), (len(cross), 4, 64, 7))
        ids = raw[..., 3:5]
        check(
            (ids >= 0).all()
            and (ids == ids.astype(int)).all()
            and (ids[..., 0] != ids[..., 1]).all()
            and (raw[..., 5] >= raw[..., 6]).all(),
            "top candidates",
        )


def geometry(gram):
    x = numbers(gram, (2, 4, 4))
    check(
        np.allclose(x, x.transpose(0, 2, 1), rtol=0, atol=1e-10)
        and np.linalg.eigvalsh(x).min() >= -1e-10,
        "weight Gram",
    )
    norms = np.sqrt(np.diagonal(x, axis1=-2, axis2=-1))
    check(norms.min() > 0, "actual edits")
    ratios = norms[:, 2:] / norms[:, 1:2]
    cosine = x[:, 1, 2:] / (norms[:, 1:2] * norms[:, 2:])
    return {
        "norms": norms.tolist(),
        "ratio": ratios.tolist(),
        "cosine": cosine.tolist(),
        "valid": ((abs(ratios - 1) <= 0.05) & (abs(cosine) <= 0.05)).all(1).tolist(),
    }


def load(root):
    weights, _, groups = p.selection(root)
    jobs, meta = d.old.d.intake.load(root, p, "willow", 441, validate)
    fit = preflight.read(root / "pivot-birch.json")
    gram = jobs[0][0]["gram"]
    check(
        not set(meta["tokens"]).intersection(fit["tokens"])
        and all(
            x["restored"] == weights and x["gram"] == gram for job in jobs for x in job
        ),
        "independent lists and parameters",
    )
    meta["hashes"]["pivot-birch.json"] = p.CALIBRATION
    return jobs, {
        **meta,
        "spec": p.spec(),
        "sets": groups,
        "weights": weights,
        "edits": geometry(gram),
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
        check(np.array_equal(a[:, :, 0, 3], full(k)), "full reopening")
        if k == p.NATIVE:
            check((a[:, :, 0] == full(k)[:, :, None, :]).all(), "four native paths")
        raw = decode(a, labels, not i % 2)
        raw["T"] = native["correct"][:, :, None, None] & (
            raw["win"] == np.array([right, left])[None, :, None, None]
        )
        raw["C"] = native["correct"][:, :, None, None] & raw["correct"]
        arms[k] = {}
        for idx, key in enumerate(p.arms(k)):
            arms[k][key] = [
                {name: y[:, :, idx, j] for name, y in raw.items()} for j in range(4)
            ]
    return {
        "native": native,
        "eligibility": r.base.cube.prev.prev.eligibility(native),
        "controls": controls,
        "responses": {
            k: {
                m: col(lambda v, k=k, m=m: v["responses"][k][m])
                for m in ("original", *p.MODES)
            }
            for k in (p.NATIVE, *p.LEVELS)
        },
        "arms": arms,
    }
