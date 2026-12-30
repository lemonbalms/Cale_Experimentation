"""Validate treatment geometry and the four-letter vocabulary records."""

import numpy as np

from experiments.cale import pivot_aspen as p
from experiments.cale import pivot_maple_data as old
from experiments.cale.causal_stats import check

r, numbers = old.r, old.numbers


def score(z, shape, n):
    x = numbers(z, (*shape, 64, n + 4))
    a, b, u, v = np.moveaxis(x[..., -4:], -1, 0)
    check(
        (a != b).all()
        and (u >= v).all()
        and ((a >= 0) & (b >= 0)).all()
        and (a == a.astype(int)).all()
        and (b == b.astype(int)).all(),
        "vocabulary indices",
    )
    check((x[..., :n] <= u[..., None]).all(), "maximum")
    for j in range(26 if n == 26 else 4):
        y = x[..., j]
        check(
            np.where(a == 32 + j, y == u, y <= v).all()
            and ((b != 32 + j) | (y == v)).all(),
            "letter check",
        )
    return x


def validate(row, i):
    check(
        set(row)
        == {
            "scores",
            "values",
            "steps",
            "rotations",
            "restored",
            "cross",
            "paths",
            "readout",
            "geometry",
        }
        and tuple(row["scores"]) == p.arms(i)
        and tuple(row["cross"]) == tuple(row["values"]) == (p.NATIVE, *p.sources(i))
        and tuple(row["steps"]) == (*p.LEVELS, *(p.SWAPS if i < 16 else ()))
        and tuple(row["paths"]) == p.SCENARIOS
        and tuple(row["readout"]) == p.READS
        and tuple(row["rotations"]) == ("core", "column." + p.NATIVE, "column.core"),
        "arm inventory",
    )
    for v in row["scores"].values():
        r.base.r.screen.validate(v)
    for n, bank in row["cross"].items():
        numbers(row["values"][n], (64,))
        check(tuple(bank) == p.cells(n), "coverage")
        score(list(bank.values()), (len(bank),), 26)
        a = row["scores"][n]
        check(
            bank["base"]
            == [
                x + y + z
                for x, y, z in zip(a["letters"], a["top"], a["values"], strict=True)
            ],
            "untouched endpoint",
        )
    for k, x in row["steps"].items():
        t = numbers(x, (64,))
        if k in p.LEVELS:
            check(np.array_equal(-t[::2], t[1::2]), "opposite paired steps")
    for k, v in row["rotations"].items():
        if k == "core":
            r.validate_gram(v, (64,))
        else:
            old.gram(v, 2)
    for entry in row["paths"].values():
        check(tuple(entry) == ("full", "parts"), "grids")
        for label, n in (("full", 16), ("parts", 64)):
            score(entry[label], (n,), 5)
        check(
            entry["full"][0] == entry["parts"][0]
            and entry["full"][-1] == entry["parts"][-1],
            "grid endpoints",
        )
    for bank in row["readout"].values():
        check(tuple(bank) == p.EDITS, "weight edits")
        score(list(bank.values()), (len(bank),), 5)


def geometry(info):
    projection = numbers(info["projection"], (2,))
    q = numbers(info["grams"], (2, 4, 4))
    check(
        len(info) == 3
        and r.base.r.digest(info["identity"])
        and np.allclose(q, q.transpose(0, 2, 1), atol=1e-12, rtol=0)
        and np.linalg.eigvalsh(q).min() >= -1e-10
        and np.allclose(q[:, 0, 0], projection**2, rtol=1e-9, atol=1e-12),
        "row projection",
    )
    size = np.sqrt(np.diagonal(q, axis1=1, axis2=2))
    check(size.min() > 0, "nonzero edit")
    ratio = size[:, 1:] / size[:, :1]
    cos = q[:, 0, 1:] / (size[:, :1] * size[:, 1:])
    actual = q[:, 1, 2:] / (size[:, 1:2] * size[:, 2:])
    return {
        **info,
        "ratio": ratio.tolist(),
        "alignment": cos.tolist(),
        "cosine": actual.tolist(),
        "matched": bool(
            (abs(ratio - 1) <= 0.05).all()
            and (abs(cos - [1, 0, 0]) <= 0.05).all()
            and (abs(actual) <= 0.05).all()
        ),
    }


def load(root):
    hashes, _, _ = p.old.old.selection(root)
    jobs, meta = old.d.old.d.intake.load(root, p, "aspen", 449, validate)
    info = jobs[0][0]["geometry"]
    for job in jobs:
        for j, row in enumerate(job):
            check(
                row["geometry"] == info and row["restored"] == hashes, "weight identity"
            )
            if j < 8:
                for k in p.SWAPS:
                    t = np.array(row["steps"][k])
                    u = np.array(job[j + 8]["steps"][k])
                    if k == "cross":
                        u = u[np.arange(64) ^ 1]
                    check(np.array_equal(t, -u), "paired transfer")
    return jobs, {
        **meta,
        "spec": p.spec(),
        "weights": hashes,
        "geometry": geometry(info),
    }


def compact(a, ids):
    # 96 x 2 endpoints x 26 letters and four full-vocabulary fields
    chosen = np.take_along_axis(a, ids[..., None] - 32, axis=2)
    return np.concatenate((a[:, :, :4], chosen, a[:, :, -4:]), axis=2)


def win(x):
    return np.where(x[..., -2] > x[..., -1], x[..., -4], -1)


def align(jobs, i):
    group = i // 8
    pairs = p.pairs()[96 * group : 96 * (group + 1)]
    left, right = map(ord, p.PANELS[group])
    flip = [ord(a[-1]) == right for a, b in pairs]
    first = np.array([[ord(a[0]) - 33] * 2 for a, b in pairs])
    ends = np.tile([left - 33, right - 33], (96, 1))
    truth = ends if i % 2 else first

    def col(f):
        def read(job):
            x = np.asarray(f(job[i]))
            return x.reshape(32, 2, *x.shape[1:])

        out = r.base.order([read(job) for job in jobs])
        out[flip] = out[flip, ::-1]
        return out

    def grid(f):
        return col(lambda row: np.asarray(f(row)).transpose(1, 0, 2))

    values = {
        k: col(lambda row, k=k: row["values"][k]) for k in (p.NATIVE, *p.sources(i))
    }
    scores = {
        k: {
            label: col(lambda v, k=k, label=label: v["cross"][k][label])
            for label in p.cells(k)
        }
        for k in values
    }
    original = scores[p.NATIVE]["base"]
    y = np.take_along_axis(original, truth[..., None] - 32, axis=2)[:, :, 0]
    lead = y - np.where(
        original[:, :, -4] == truth, original[:, :, -1], original[:, :, -2]
    )
    ok = win(original) == truth
    check(np.array_equal(lead > 0, ok), "strict winners")
    paths = {
        s: {
            k: grid(lambda row, k=k, s=s: row["paths"][s][k]) for k in ("full", "parts")
        }
        for s in p.SCENARIOS
    }
    base = {"native": compact(original, first)}
    for k in ("base", "drop", "neg", "pos"):
        base[k] = compact(scores["core"][k], first)
    for s, k, label in (("natural", "drop", "direct"), ("fixed", "pos", "fixed")):
        z = paths[s]["full"]
        check(np.array_equal(z[:, :, 0], base[k]), "grid origin")
        base[label] = z[:, :, -1]
    readout = {}
    for k, x in base.items():
        b = {q: col(lambda row, k=k, q=q: row["readout"][k][q]) for q in p.EDITS}
        check(
            np.array_equal(b["A"][..., 2], x[..., 2])
            and np.array_equal(b["C"][..., 0], x[..., 0])
            and np.array_equal(b["A"][..., 0], b["joint"][..., 0])
            and np.array_equal(b["C"][..., 2], b["joint"][..., 2])
            and all(
                np.array_equal(v[..., [1, 3, 4]], x[..., [1, 3, 4]]) for v in b.values()
            ),
            "row isolation",
        )
        readout[k] = {**b, "untouched": x}
    controls = {
        k: old.distance(col(lambda row, k=k: row["rotations"]["column." + k]))
        for k in (p.NATIVE, "core")
    }
    turns = r.turns(col(lambda row: row["rotations"]["core"]))
    return {
        "eligibility": r.base.cube.prev.prev.eligibility({"lead": lead}),
        "first": first,
        "ends": ends,
        "truth": truth,
        "ok": ok,
        "values": values,
        "scores": scores,
        "paths": paths,
        "readout": readout,
        "column": controls,
        "input": turns,
    }
