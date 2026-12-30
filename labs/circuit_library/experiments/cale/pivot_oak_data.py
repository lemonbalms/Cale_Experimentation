"""Validate physical intervention fingerprints and reconstruct per-stem trials."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_aspen_data as a
from experiments.cale import pivot_oak as p
from experiments.cale.causal_stats import check

r, numbers, win = a.r, a.numbers, a.win


def inventory(k):
    return ("native",) if k == p.NATIVE else p.states(k)


def validate(row, i):
    records = row["readout"]
    check(
        set(row)
        == {"steps", "grams", "scores", "values", "restored", "readout", "calibration"}
        and tuple(records) == tuple(row["values"]) == (p.NATIVE, *p.SOURCES)
        and tuple(row["scores"]) == p.ARMS
        and tuple(row["grams"]) == p.SWAPS
        and set(row["steps"]) == {"core", "bd", "applied.pulse", "applied.core"},
        "frame inventory",
    )
    for q in row["scores"].values():
        r.base.r.screen.validate(q)
    for k, y in row["steps"].items():
        values = numbers(y, (64,))
        if k in ("core", "bd"):
            check(np.array_equal(values[::2], -values[1::2]), "swapped inputs")
    for k, gram in row["grams"].items():
        g = r.validate_gram(gram, (64,))
        step = np.asarray(row["steps"]["applied." + k])
        check((step**2 <= g[:, 0, 0] + 1e-8).all(), "input length")
        if k == "pulse":
            check((abs(step - p.PULSE) < 0.05 * p.PULSE).all(), "fixed perturbation")
    for k, states in records.items():
        numbers(row["values"][k], (64,))
        check(tuple(states) == inventory(k), "state inventory")
        for q, cells in states.items():
            check(
                tuple(cells) == p.variants(k, q)
                and cells["original"] == cells["restore"],
                "component restoration",
            )
            y = a.score(list(cells.values()), (len(cells),), 5)
            check(
                (y[..., [0, 1, 3, 4]] == y[0:1, ..., [0, 1, 3, 4]]).all(),
                "non-C score changed",
            )
            # If C never ranks in the top two, both winners must stay fixed.
            outside = (y[..., -4:-2] != 34).all(-1)
            check(
                (
                    ~(outside & outside[0]) | (y[..., -4:] == y[:1, ..., -4:]).all(-1)
                ).all(),
                "non-C top two",
            )
        v = row["scores"][k]
        compact = states["native" if k == p.NATIVE else "live"]["original"]
        check(
            all(
                u[:4] == q[:4] and top + values == q[-4:]
                for u, q, top, values in zip(
                    v["letters"], compact, v["top"], v["values"], strict=True
                )
            ),
            "native scores",
        )


def geometry(info):
    n = len(p.EDITS)
    check(
        info["counts"] == [4608, 4608]
        and len(info["components"]) == len(info["edited"]) == n
        and len(info["inputs"]) == 2
        and all(
            r.base.r.digest(h)
            for h in [
                info["row"],
                info["direction"],
                *info["inputs"],
                *info["edited"],
                *info["components"],
            ]
        ),
        "weight identity",
    )
    g = numbers(info["gram"], (n, n))
    sizes = np.sqrt(np.diag(g))
    check(
        (sizes > 0).all()
        and np.allclose(g, g.T, atol=1e-10, rtol=0)
        and np.linalg.eigvalsh(g).min() >= -1e-9,
        "readout gram",
    )
    target = -float(info["projection"])
    check(abs(target) > 1e-8, "nonzero direction")
    ideal = numbers(info["ideal"], (n,))
    check(
        (ideal > 0).all()
        and np.allclose(
            ideal[[2, 3, 4, 5, 6]], ideal[2] * np.array([1, 0.5, 1, 1, 1]), atol=1e-10
        )
        and abs(ideal[0] - abs(target)) < 1e-9,
        "planned doses",
    )
    along = numbers(info["along"], (n,)) / target
    check((numbers(info["calibration_mae"], (2, n)) >= 0).all(), "calibration")
    err = numbers(info["error"], (n,))
    check((err >= 0).all() and (abs(sizes - ideal) <= err + 1e-8).all(), "quantization")
    cos = g / (sizes[None, :] * sizes[:, None])
    angles = cos[2, [5, 6]]
    matching = bool(
        (abs(angles) <= 0.05).all()
        and (abs(sizes[[5, 6]] / sizes[2] - 1) <= 0.05).all()
        and (abs(along - [1, 1, 1, 0.5, -1, 0, 0]) <= 0.05).all()
        and (abs(sizes / ideal - 1) <= 0.05).all()
    )
    return {
        "matched": matching,
        "sizes": sizes.tolist(),
        "along": along.tolist(),
        "cosines": angles.tolist(),
        "ratio": (sizes[[5, 6]] / sizes[2]).tolist(),
    }


def load(root):
    jobs, meta = a.old.d.old.d.intake.load(root, p, "oak", 453, validate)
    info = jobs[0][0]["calibration"]
    weights, _, _ = p.old.old.old.selection(root)
    check(len(info["archive"]) == 3, "all archives")
    for j, h in enumerate(info["archive"]):
        name = f"pivot-449/aspen-{j}.json"
        raw = (root / name).read_bytes()
        check(
            hashlib.sha256(raw).hexdigest() == h
            and json.loads(raw)["tokens"] not in meta["tokens"],
            "archive vs holdout",
        )
        meta["hashes"][name] = h
    for job in jobs:
        for v in job:
            check(
                v["calibration"] == info and v["restored"] == weights,
                "shared calibration",
            )
    return jobs, {
        **meta,
        "weights": weights,
        "spec": p.spec(),
        "calibration": info,
        "geometry": geometry(info),
    }


def margin(y, truth):
    # The margin of the intended answer over the strongest other vocabulary item.
    idx = np.where(truth >= 36, 4, truth - 32)
    selected = np.take_along_axis(y, idx[..., None], axis=2)[..., 0]
    return selected - np.where(y[..., -4] == truth, y[..., -1], y[..., -2])


def align(jobs, i):
    group = i // 8
    pairs = p.pairs()[96 * group : 96 * (group + 1)]
    left, right = [ord(c) - 33 for c in p.PANELS[group]]
    flip = [ord(a[-1]) - 33 == right for a, b in pairs]
    start = np.asarray([[ord(a[0]) - 33] * 2 for a, b in pairs])
    ends = np.tile([left, right], (96, 1))
    truth = ends if i % 2 else start

    def read(f):
        def chunk(row):
            x = np.asarray(f(row))
            return x.reshape(32, 2, *x.shape[1:])

        out = r.base.order([chunk(job[i]) for job in jobs])
        out[flip] = out[flip, ::-1]
        return out

    data = {}
    for k in (p.NATIVE, *p.SOURCES):
        data[k] = {}
        for q in inventory(k):

            def column(v, key=k, state=q):
                return np.stack(list(v["readout"][key][state].values()), axis=1)

            grid = read(column)
            data[k][q] = {}
            for z, key in enumerate(p.variants(k, q)):
                y = grid[:, :, z]
                check(
                    np.array_equal(margin(y, truth) > 0, win(y) == truth),
                    "strict vocabulary",
                )
                if group == 2:
                    check(
                        np.array_equal(
                            y[..., 4],
                            np.take_along_axis(y, start[..., None] - 32, axis=2)[
                                ..., 0
                            ],
                        ),
                        "first label",
                    )
                data[k][q][key] = y
        base = read(lambda v, k=k: v["scores"][k]["letters"])
        col = data[k]["native" if k == p.NATIVE else "live"]["original"]
        check(
            np.array_equal(
                col[..., 4],
                np.take_along_axis(base, start[..., None] - 32, axis=2)[..., 0],
            ),
            "first item",
        )
    native = data[p.NATIVE]["native"]["original"]
    lead = margin(native, truth)
    return {
        "data": data,
        "truth": truth,
        "alt": ends[:, ::-1],
        "ok": win(native) == truth,
        "eligibility": r.base.cube.prev.prev.eligibility({"lead": lead}),
        "input": {k: r.turns(read(lambda v, k=k: v["grams"][k])) for k in p.SWAPS},
        "values": {
            k: read(lambda v, k=k: v["values"][k]) for k in (p.NATIVE, *p.SOURCES)
        },
    }
