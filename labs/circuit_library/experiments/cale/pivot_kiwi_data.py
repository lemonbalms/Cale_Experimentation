"""Audit weighted axes, frozen-mixer predictions and observations independently."""

import numpy as np

from experiments.cale import pivot_kiwi as p
from experiments.cale import pivot_pear_data as pear
from experiments.cale import pivot_plum_data as prior
from experiments.cale.causal_stats import check

TOKENS = [
    "db3d42cc420e03fca0599a3c61157cfcd3b2fd53a306e20c57984590729212b6",
    "e1ee75b51c518a29063840c33b6ca49529a26e30605f430b690de8f6f362c779",
    "1195ff7d406e409df3507ff5215ca869a10e47605e6de27c8c670149ffd10a80",
]
metrics, READERS = pear.metrics, pear.READERS
BRANCHES = (*p.BASES, *(a + "_" + s for a in p.EDITS for s in p.NULLS))
NAMES = {"host", *(a + "_" + s for a in BRANCHES for s in ("source", "live", "frozen"))}


def validate_route(r):
    check(
        set(r) == {"scores", "controls", "weights", "predictions", "step"}
        and set(r["scores"]) == NAMES
        and set(r["controls"]) == set(p.DIRECT)
        and set(r["weights"]) == set(p.EDITS)
        and set(r["predictions"]) == set(p.BASES),
        "arm inventory",
    )
    score = r["scores"]
    check(np.array_equal(score["host"], score["original_live"]), "host restoration")
    step = prior.numbers(r["step"], (64,))
    for arm in p.BASES:
        z = prior.numbers(r["predictions"][arm], (64, 9))
        check(
            np.allclose(z[:, 7], z[:, 8], atol=1e-10, rtol=1e-11)
            and not z[step == 0].any(),
            "forward and reverse",
        )
        if arm != "original":
            rec = r["weights"][arm]
            check(
                set(rec) == {"gram", "ideal", "remaining", "alignment"},
                "column inventory",
            )
            prior.turns.validate_gram(rec["gram"], (64,))
            for k in ("ideal", "remaining", "alignment"):
                prior.numbers(rec[k], (64,))
            a = np.asarray(rec["alignment"])
            check(
                (abs(a) <= 1 + 1e-10).all()
                and (arm != "local" or np.allclose(a, 1, atol=1e-10, rtol=0)),
                "axis alignment",
            )
        for stage in p.STAGES[:2]:
            name = arm + "_" + stage
            rec = r["controls"][name]
            check(set(rec) == {"gram", *p.NULLS}, "control inventory")
            gram = prior.turns.validate_gram(rec["gram"], (64,))
            zero = gram[:, 0, 0] == 0
            check(
                zero[step == 0].all()
                and np.array_equal(
                    np.asarray(score[name])[zero],
                    np.asarray(score[arm + "_source"])[zero],
                ),
                "zero step",
            )
            check(
                np.array_equal(gram, r["controls"][arm + "_live"]["gram"]),
                "paired turns",
            )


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
    for r in row["routes"].values():
        validate_route(r)


def load(root):
    jobs, meta = prior.load(
        root, plan=p, key="kiwi", number=509, validator=validate, tokens=TOKENS
    )
    return jobs, {**meta, "readers": READERS}


def read(jobs, i, *path):
    return prior.read(jobs, i, *path, plan=p)


def geometry(gram, size, rem, align):
    def group(x):
        return np.linalg.norm(x.reshape(32, 3, 2), axis=0)

    dose = prior.turns.turns(gram)["group"]
    norm = group(size)

    def ratio(a):
        return np.divide(a, norm, out=np.zeros_like(norm), where=norm > 0)

    err = float(abs(ratio(group(np.sqrt(gram[..., 0, 0]))) - 1).max())
    residual = float(ratio(group(rem)).max())
    return {
        **dose,
        "error": err,
        "remaining": residual,
        "valid": dose["matched"] and max(err, residual) <= 0.05,
        "alignment": float(align.mean()),
        "min_alignment": float(align.min()),
    }


def context(jobs, i, g):
    truth, ctx = prior.context(jobs, i, g, plan=p, edges=p.DIRECT)
    ctx["weights"] = {
        k: geometry(
            *(
                read(jobs, i, "routes", g, "weights", k, name)
                for name in ("gram", "ideal", "remaining", "alignment")
            )
        )
        for k in p.EDITS
    }
    return truth, ctx
