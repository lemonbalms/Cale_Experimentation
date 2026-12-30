"""Check the four denominators, blocked terms and native source replay."""

import numpy as np

from experiments.cale import pivot_guava as p
from experiments.cale import pivot_pear_data as pear
from experiments.cale import pivot_plum_data as prior
from experiments.cale.causal_stats import check
from experiments.cale.pivot_beech_data import bf16

TOKENS = [
    "00d1819db21de43eecaa57b4473d4a36fdb5bed3d8ce613367ebeeb967c9851f",
    "178ef550a99b3d3694a14a5d614c5fdc820ab4664c9a4698df9acff17c462c6c",
    "b94a4c83ea425fd3491cda116351897f88c5f4cc5d4b21f76bb9de71ab61df76",
]
READERS = pear.READERS
NAMES = {
    "host",
    *(k + "_" + s for k in p.MATRICES for s in ("source", "live", "frozen")),
}
VIEWS = ("rows", *p.NULLS)


def verify_norms(norms):
    q, c, e, a, b, h, k, geometry, lo, hi = np.moveaxis(norms, -1, 0)
    check(
        (q > 0).all() and (e >= 0).all() and (k >= 0).all() and ((q + c) > 0).all(),
        "physical norm",
    )
    for cross, square in ((c, e), (h, k)):
        check((cross**2 <= 4 * q * square + 1e-10).all(), "dot bound")
    check(
        np.allclose(a, 1 / np.sqrt(q), atol=1e-9, rtol=2e-6)
        and np.allclose(b, 1 / np.sqrt(q + c + e), atol=1e-9, rtol=2e-6),
        "observed inverse RMS",
    )
    check(
        np.allclose(
            geometry, 1 / np.sqrt(q + h + k) - 1 / np.sqrt(q), atol=1e-10, rtol=1e-9
        ),
        "geometry formula",
    )
    check(np.all(a + lo > 0) and np.all(a + hi > 0), "forecast inverse RMS")


def check_grid(item):
    check(
        set(item) == {*VIEWS, "gram", "values", "misses", "norms", "forecast"},
        "grid fields",
    )
    vals = prior.numbers(item["values"], (64, 2))
    check(np.array_equal(bf16(vals), vals), "rounded product")
    null = vals[:, 0] == vals[:, 1]
    gram = prior.turns.validate_gram(item["gram"], (64,))
    forecasts = prior.numbers(item["forecast"], (64, 3, 3))
    norms = prior.numbers(item["norms"], (64, 4, 10))
    misses = prior.numbers(item["misses"], (64, 4))
    check(
        np.array_equal(misses, np.floor(misses))
        and (misses >= 0).all()
        and (misses <= 8192).all()
        and not misses[:, 0].any(),
        "coordinate mismatch",
    )
    check(
        np.array_equal(misses[null, 2], misses[null, 3]) and not misses[null, 1].any(),
        "zero step replay",
    )
    verify_norms(norms)
    check(
        np.allclose(
            norms[:, :, 2].sum(1) * 2048, gram[:, 0, 0], rtol=1e-10, atol=1e-10
        ),
        "displacement energy",
    )
    check(
        not gram[null].any()
        and not forecasts[null].any()
        and not norms[null, :, 5:].any(),
        "null change",
    )
    z = {k: prior.numbers(item[k], (64, 14)) for k in VIEWS}
    check(all(np.all(v[null] == v[null, :1]) for v in z.values()), "no-op output")
    for k in p.NULLS:
        check(np.array_equal(z[k][:, 13], z["rows"][:, 13]), "rotation origin")
    for j in range(4):
        keep = norms[:, j, 3] == norms[:, j, 4]
        check(
            np.array_equal(z["rows"][keep, 1 + j], z["rows"][keep, 0])
            and np.array_equal(z["rows"][keep, 5 + j], z["rows"][keep, 9]),
            "unchanged branch",
        )
    return vals


def validate_route(r, i):
    keys = ("own", *(("cross", "return") if i % 2 else ()))
    check(
        set(r) == {"records", "geometry", "scores", "controls"}
        and not r["controls"]
        and set(r["records"]) == {a + "_" + b for a in p.MATRICES for b in keys}
        and set(r["scores"]) == NAMES,
        "inventory",
    )
    check(r["scores"]["host"] == r["scores"]["original_live"], "natural")
    check(pear.weight(r["geometry"])["valid"], "column matched")
    for src in keys:
        a, b = [check_grid(r["records"][m + "_" + src]) for m in p.MATRICES]
        check(np.array_equal(a, b), "same endpoints")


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
        validate_route(r, i)


def load(root):
    jobs, meta = prior.load(
        root, plan=p, key="guava", number=521, validator=validate, tokens=TOKENS
    )
    geo = {}
    for g in p.CHANNELS:
        sample = jobs[0][0]["routes"][g]["geometry"]
        check(
            all(r["routes"][g]["geometry"] == sample for rows in jobs for r in rows),
            "same matrix",
        )
        geo[g] = pear.weight(sample)
    return jobs, {**meta, "readers": READERS, "geometry": geo}


def read(jobs, i, *path):
    return prior.read(jobs, i, *path, plan=p)


def extract(jobs, i, g, mat, source):
    # The first-cue forward pass precedes the last-cue one. Both reciprocal
    # interchanges are written by the latter, in the exact same row order.
    key = "return" if source == "cross" and not i % 2 else source
    j = i + 1 if key == "return" else i

    def take(k):
        return read(jobs, j, "routes", g, "records", mat + "_" + key, k)

    return {
        "values": take("values"),
        "gram": take("gram"),
        "forecast": take("forecast"),
        "norms": take("norms"),
        "misses": take("misses"),
        **{k: take(k) for k in VIEWS},
    }


def verify_mapping(bank):
    for cue in ("first", "last"):
        opposite = "last" if cue == "first" else "first"
        check(
            np.array_equal(
                bank[cue]["cross"]["values"], bank[opposite]["own"]["values"]
            ),
            "wrong cue pair",
        )
