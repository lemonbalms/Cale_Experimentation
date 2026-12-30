"""Verify every Qwen4 score and align trials before computing paired effects."""

import numpy as np

from experiments.cale import pivot_grove_data as d
from experiments.cale import pivot_maple as p
from experiments.cale.causal_stats import check

r, numbers = d.r, d.numbers
KINDS = ("match", "plus", "minus")
PATHS = ("held", "live")
TARGETS = tuple(map(str, p.TARGETS))


def gram(raw, n):
    a = numbers(raw, (64, n, n))
    check(
        np.array_equal(a, a.swapaxes(-1, -2)) and np.linalg.eigvalsh(a).min() >= -1e-7,
        "positive Gram matrix",
    )
    return a


def scores(data, shape):
    z = numbers(data, (*shape, 64, 7))
    ids = z[..., 3:5]
    check(
        (ids >= 0).all()
        and (ids == ids.astype(int)).all()
        and (ids[..., 0] != ids[..., 1]).all()
        and (z[..., 5] >= z[..., 6]).all(),
        "candidate identity",
    )
    return z


def validate(v, i):
    check(
        set(v)
        == {
            "scores",
            "projected",
            "turns",
            "rotations",
            "restored",
            "cross",
            "split",
            "messages",
            "margins",
            "values",
        }
        and tuple(v["scores"]) == p.ARMS
        and tuple(v["cross"]) == tuple(v["values"]) == (p.NATIVE, *p.SOURCES)
        and tuple(v["rotations"]) == p.CONTEXTS
        and all(
            tuple(v[f]) == p.LEVELS
            for f in ("split", "messages", "margins", "projected", "turns")
        ),
        "frame inventory",
    )
    for score in v["scores"].values():
        r.base.r.screen.validate(score)
    for k, arms in v["cross"].items():
        numbers(v["values"][k], (64,))
        check(tuple(arms) == p.arms(k), "signed writes")
        scores(list(arms.values()), (len(arms),))
    for k, columns in v["rotations"].items():
        check(tuple(columns) == tuple(map(str, p.SCALES)), "signed levels")
        for x in columns.values():
            gram(x, 2)
    for k in p.LEVELS:
        x = r.validate_gram(v["turns"][k], (64,))
        check(
            (numbers(v["projected"][k], (64,)) ** 2 <= x[:, 0, 0] + 1e-7).all(),
            "input geometry",
        )
        q = v["split"][k]
        u = v["messages"][k]
        check(tuple(q) == p.REFERENCES, "reference")
        scores(list(q.values()), (2, 16))
        scores(u, (32,))
        for a, j in (("base", 31), ("drop", 0)):
            check(q[a][15] == u[j] == v["cross"][k][a], "write endpoints")
        check(tuple(v["margins"][k]) == TARGETS, "targets")
        for paths in v["margins"][k].values():
            check(tuple(paths) == PATHS, "margin paths")
            for record in paths.values():
                check(
                    set(record) == {"scores", "grams", "ideal"}
                    and tuple(record["scores"]) == KINDS,
                    "matched conditions",
                )
                gram(record["grams"], 6)
                numbers(record["ideal"], (64,), True)
                scores(list(record["scores"].values()), (3, 2))


def load(root):
    hashes, _, _ = p.old.selection(root)
    jobs, meta = d.old.d.intake.load(root, p, "maple", 445, validate)
    check(
        all(v["restored"] == hashes for j in jobs for v in j),
        "output column restoration",
    )
    return jobs, {**meta, "spec": p.spec(), "weights": hashes}


def distance(g):
    a, b = g[..., 0, 0].sum(), g[..., 1, 1].sum()
    check(min(a, b) > 0, "nonzero column")
    ratio = float(np.sqrt(b / a))
    cosine = float(g[..., 0, 1].sum() / np.sqrt(a * b))
    return {
        "ratio": ratio,
        "cosine": cosine,
        "valid": abs(ratio - 1) <= 0.05 and abs(cosine) <= 0.05,
    }


def margin_geometry(g, ideal):
    # Same perturbation on base/drop before rounding. Quantify realized effects.
    y = g.sum(axis=(0, 1))
    d = np.sqrt(y.diagonal())
    total = np.sqrt(ideal.sum())
    check(total > 0 and min(d) > 0, "nonzero movement")
    cos = [float(y[0, q] / (d[0] * d[q])) for q in (2, 4)]
    dif = [
        float(np.sqrt(max(0, y[i, i] + y[i + 1, i + 1] - 2 * y[i, i + 1])) / total)
        for i in (0, 2, 4)
    ]
    return {
        "ratio": (d / total).tolist(),
        "cosine": cos,
        "drift": dif,
        "matched": bool(max(abs(d / total - 1)) <= 0.05 and max(map(abs, cos)) <= 0.05),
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

    native = d.decode(full(p.NATIVE), labels, not i % 2)

    def from_rows(fn):
        z = col(fn)
        x = d.decode(z, labels, not i % 2)
        shape = (96, 2) + (1,) * (z.ndim - 3)
        orig = native["correct"].reshape(shape)
        x["T"] = orig & (x["win"] == np.array([right, left]).reshape((1, *shape[1:])))
        x["C"] = orig & x["correct"]
        return x

    def grid(fn):
        return from_rows(lambda v: np.asarray(fn(v)).transpose(1, 0, 2))

    def unstack(x, j):
        return {k: v[:, :, j] for k, v in x.items()}

    vals = {}
    arms = {}
    for k in (p.NATIVE, *p.SOURCES):
        vals[k] = col(lambda v, k=k: v["values"][k])
        check(
            np.array_equal(col(lambda v, k=k: v["cross"][k]["base"]), full(k)),
            "base scores",
        )
        a = grid(lambda v, k=k: list(v["cross"][k].values()))
        arms[k] = {q: unstack(a, j) for j, q in enumerate(p.arms(k))}
    rotations = {
        k: {
            str(n): distance(col(lambda v, k=k, n=n: v["rotations"][k][str(n)]))
            for n in p.SCALES
        }
        for k in p.CONTEXTS
    }
    controls, split, messages, margins = {}, {}, {}, {}
    for k in p.LEVELS:
        controls[k] = d.old.geometry(
            col(lambda v, k=k: v["turns"][k]), col(lambda v, k=k: v["projected"][k]), k
        )
        split[k] = {q: grid(lambda v, q=q, k=k: v["split"][k][q]) for q in p.REFERENCES}
        messages[k] = grid(lambda v, k=k: v["messages"][k])
        margins[k] = {}
        for target in TARGETS:
            margins[k][target] = {}
            for path in PATHS:

                def read(v, k=k, target=target, path=path):
                    return v["margins"][k][target][path]

                margins[k][target][path] = {
                    "geometry": margin_geometry(
                        col(lambda v, read=read: read(v)["grams"]),
                        col(lambda v, read=read: read(v)["ideal"]),
                    ),
                    **{
                        m: grid(lambda v, m=m, read=read: read(v)["scores"][m])
                        for m in KINDS
                    },
                }
    return {
        "native": native,
        "eligibility": r.base.cube.prev.prev.eligibility(native),
        "values": vals,
        "rotations": rotations,
        "controls": controls,
        "arms": arms,
        "split": split,
        "messages": messages,
        "margins": margins,
    }
