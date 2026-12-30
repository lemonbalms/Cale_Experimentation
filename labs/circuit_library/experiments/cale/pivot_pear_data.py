"""Check all scalar interventions and each distinct weight or residual control."""

import numpy as np

from experiments.cale import pivot_lime_data as lime
from experiments.cale import pivot_pear as p
from experiments.cale import pivot_plum_data as prior
from experiments.cale.causal_stats import check

TOKENS = [
    "2a20a3667164d484b7f79b4100797281559012eafb485443c4717198da0a61e4",
    "3e139f2b0ee7e9afe187f6a1e690e0c8390cbf76ae0846fc387ff82ec8494274",
    "3c3b407b0bd001d9f99fbcc79fead01d6bda00ca46894aa4689582ac68cc8cd0",
]
READERS = {
    "ca": prior.prev.ORIGINAL["reader"],
    "db": "d9e7de78b5526654fc4475dfd649fdf59f8337b67c7f4524b2b63de6e67e5983",
}
NAMES = {"host", "switch", *p.MOVES}
for mat in p.MATRICES:
    NAMES.update(p.arm(mat, k, "live") for k in ("host", "switch"))
    NAMES.update(p.arm(mat, k, s) for k in p.FOCUS for s in p.ARCS)


def weight(rec):
    check(set(rec) == {"gram", "ideal", "remaining", "original"}, "column fields")
    gram = prior.turns.validate_gram(rec["gram"], ())
    ideal, full, rem = prior.numbers(
        [rec[k] for k in ("ideal", "original", "remaining")], (3,)
    )
    check(full > 0 and abs(ideal - full) < 1e-9 and rem >= 0, "column length")
    rotation = prior.turns.dose(gram)
    ratio, err = float(rem / full), abs(float(np.sqrt(gram[0, 0]) / ideal - 1))
    return {
        **rotation,
        "remaining": ratio,
        "error": err,
        "valid": rotation["matched"] and max(ratio, err) <= 0.05,
    }


def check_scalars(grid, terms, idx, t, r):
    sv = r["scalar"]
    check(set(sv) == {"host", "switch", *p.MOVES}, "scalar inventory")
    values = {k: prior.numbers(z, (64,)) for k, z in sv.items()}
    host, sw = grid[:, 0, idx, 2], grid[:, -1, idx, 2]
    expected = {"host": host, "switch": sw}
    for j, k in enumerate(p.QUARTERS, 1):
        expected[k] = lime.bf16(sw + (host - sw) * (j / 4))
    for mode, name, src in (("switch", "sw", sw), ("native", "nt", host)):
        drop = lime.bf16(src - terms[mode][t][:, idx])
        expected[name + "_drop"] = drop
        expected[name + "_clip"] = np.clip(
            drop, np.minimum(host, sw), np.maximum(host, sw)
        )
        expected[name + "_reverse"] = lime.bf16(2 * src - drop)
    for k, x in values.items():
        check(np.array_equal(x, expected[k]), "scalar " + k)
    return values


def validate(row, i):
    check(
        set(row)
        == {
            "axis",
            "matrices",
            "down",
            "restored",
            "native",
            "rival",
            "routes",
            "scores",
            "vertices",
            "readers",
        }
        and row["readers"] == READERS
        and all(row[k] == v for k, v in prior.prev.prior.FROZEN.items())
        and row["down"] == prior.prev.ORIGINAL["down"]
        and tuple(row["scores"]) == p.ARMS
        and set(row["routes"]) == set(p.CHANNELS),
        "frame inventory",
    )
    for v in row["scores"].values():
        prior.turns.base.r.screen.validate(v)
    grid = prior.numbers(row["vertices"], (64, 8, 2, 3))
    a, b, prod = np.moveaxis(grid, -1, 0)
    check(
        np.array_equal(grid, lime.bf16(grid))
        and np.allclose(prod, lime.silu(a) * b, rtol=0.008, atol=1e-30),
        "BF16 product",
    )
    pieces = lime.terms(grid)
    for idx, (name, (_, t, _)) in enumerate(p.CHANNELS.items()):
        r = row["routes"][name]
        v = r["scores"]
        controls = r["controls"]
        check(
            set(r) == {"scalar", "scores", "controls", "weights"}
            and set(v) == NAMES
            and set(controls) == set(p.DIRECT),
            "branch inventory",
        )
        weight(r["weights"])
        values = check_scalars(grid, pieces, idx, t, r)
        for branch in p.MATRICES:
            check(
                v[p.arm(branch, "host", "live")] == v[p.arm(branch, "restore", "live")],
                "weight-specific restoration",
            )
        for k, src in p.DIRECT.items():
            item = controls[k]
            check(set(item) == {"gram", *p.NULLS}, "turns")
            gram = prior.turns.validate_gram(item["gram"], (64,))
            zero = gram[:, 0, 0] == 0
            check(
                np.array_equal(np.asarray(v[k])[zero], np.asarray(v[src])[zero]),
                "unchanged state",
            )
            if k in p.MOVES:
                check(zero[values[k] == values[src]].all(), "scalar no-op")
        for mat in ("original", "edit"):
            for k in p.FOCUS:
                check(
                    all(
                        controls[p.arm(mat, k, s)]["gram"]
                        == controls[p.arm(mat, k, "live")]["gram"]
                        for s in p.ARCS
                    ),
                    "matched stage controls",
                )


def load(root=p.ROOT):
    jobs, meta = prior.load(
        root, plan=p, key="pear", number=505, validator=validate, tokens=TOKENS
    )
    weights = {}
    for g in p.CHANNELS:
        w = jobs[0][0]["routes"][g]["weights"]
        check(
            all(r["routes"][g]["weights"] == w for job in jobs for r in job),
            "fixed column",
        )
        weights[g] = weight(w)
    return jobs, {**meta, "readers": READERS, "weights": weights}


def read(jobs, i, *path):
    return prior.read(jobs, i, *path, plan=p)


def mirror(src, deleted, opposite):
    # Compare the two rounded doses in each worker and ending independently.
    def norm(x):
        return np.linalg.norm((x - src).reshape(32, 3, 2), axis=0)

    a, b = norm(deleted), norm(opposite)
    ratio = np.divide(b, a, out=np.zeros_like(b), where=a > 0)
    err = float(abs(ratio - 1).max())
    return {"matched": bool(np.all(a > 0) and err <= 0.05), "error": err}


def context(jobs, i, g):
    truth, ctx = prior.context(jobs, i, g, plan=p, edges=p.DIRECT)
    vals = {
        k: read(jobs, i, "routes", g, "scalar", k) for k in ("host", "switch", *p.MOVES)
    }
    ctx["reflection"] = {
        s: mirror(vals[base], vals[s + "_drop"], vals[s + "_reverse"])
        for s, base in (("sw", "switch"), ("nt", "host"))
    }
    return truth, ctx, vals


def metrics(raw, truth):
    gap = prior.prev.margin(raw, truth)
    fixed = gap + np.where(raw[:, 5] == truth, raw[:, 8], raw[:, 7]) - raw[:, 9]
    check((fixed >= gap - 1e-10).all(), "rival")
    return np.stack(
        (
            raw[:, 2] - raw[:, 0],
            raw[:, 3] - raw[:, 1],
            fixed,
            gap,
            (gap > 0).astype(float),
        ),
        1,
    )
