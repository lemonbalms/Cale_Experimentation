"""Validate term-specific rotations and numerical replays before testing."""

import numpy as np

from experiments.cale import pivot_cocoa as p
from experiments.cale import pivot_pear_data as pear
from experiments.cale import pivot_plum_data as prior
from experiments.cale.causal_stats import check
from experiments.cale.pivot_beech_data import bf16

TOKENS = [
    "405bacba46b76d3cacd72912873a90136869555cdf826a381f5b6dd18177cdb8",
    "3fb6b544faf901feb124c250d921003d9c36766a118aa65a929c0cc0e83dbb81",
    "cee487b4ac0e43ebd534da25a13e45294494e18e115cebbb0e53fcab13ba6111",
]
READERS = pear.READERS
NAMES = {
    "host",
    *(k + "_" + s for k in p.MATRICES for s in p.BEHAVIOR),
}
VIEWS = ("rows", *p.NULLS)


def check_grid(item):
    check(
        set(item)
        == {*VIEWS, "gram", "streams", "values", "misses", "norms", "forecast"},
        "grid fields",
    )
    vals = prior.numbers(item["values"], (64, 2))
    check(np.array_equal(bf16(vals), vals), "rounded product")
    null = vals[:, 0] == vals[:, 1]
    gram = prior.turns.validate_gram(item["gram"], (64,))
    parts = prior.turns.validate_gram(item["streams"], (64, 4))
    forecasts = prior.numbers(item["forecast"], (64, 6, 3))
    norms = prior.numbers(item["norms"], (64, 4, 11))
    misses = prior.numbers(item["misses"], (64, 12))
    check(
        np.array_equal(misses, np.floor(misses))
        and (misses >= 0).all()
        and (misses <= 8192).all(),
        "coordinates",
    )
    check(np.array_equal(misses[null, ::2], misses[null, 1::2]), "replay no-op")
    q, d, e, r0, r1 = np.moveaxis(norms[:, :, :5], -1, 0)
    check(
        (q > 0).all()
        and (e >= 0).all()
        and ((q + d) > 0).all()
        and (d**2 <= 4 * q * e + 1e-10).all(),
        "physical terms",
    )
    check(
        np.allclose(r0, 1 / np.sqrt(q), atol=1e-9, rtol=2e-6)
        and np.allclose(r1, 1 / np.sqrt(q + d + e), atol=1e-9, rtol=2e-6),
        "observed inverse RMS",
    )
    check(
        np.allclose(parts.sum(1), gram, rtol=1e-10, atol=1e-10)
        and np.allclose(parts[:, :, 0, 0], e * 2048, atol=1e-10, rtol=1e-10),
        "stream grams",
    )
    check(
        not gram[null].any()
        and not forecasts[null].any()
        and not norms[null, :, 5:].any(),
        "null change",
    )
    z = {k: prior.numbers(item[k], (64, len(p.STATES))) for k in VIEWS}
    check(all(np.all(v[null] == v[null, :1]) for v in z.values()), "no-op output")
    for k in p.NULLS:
        check(np.array_equal(z[k][:, -1], z["rows"][:, -1]), "rotation origin")
    for group, mask in p.GROUPS.items():
        at = [j for j in range(4) if mask & (1 << j)]
        same = (r0[:, at] == r1[:, at]).all(1)
        for key, idx in (("solo", 0), ("rest", 1)):
            check(
                np.array_equal(
                    z["rows"][same, p.STATES.index(key + group)], z["rows"][same, idx]
                ),
                "stream exchange",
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
        root, plan=p, key="cocoa", number=525, validator=validate, tokens=TOKENS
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
        "streams": take("streams"),
        "forecast": take("forecast"),
        "norms": take("norms"),
        "misses": take("misses"),
        **{k: take(k) for k in VIEWS},
    }


def behavior(jobs, i, g, mat):
    # Native top token, strict margin and the unrounded change of two
    # already-native scores are different diagnostics.
    first = np.array(
        [ord(a[0]) - 33 for a, b in p.pairs()[96 * (i // 8) : 96 * (i // 8 + 1)]]
    )
    correct = (
        np.broadcast_to(first[:, None], (96, 2))
        if i % 2 == 0
        else np.broadcast_to([ord(c) - 33 for c in p.PANELS[i // 8][:2]], (96, 2))
    )
    out = {}
    u = 0 if g == "c129" else 1
    for key in p.BEHAVIOR:
        z = read(jobs, i, "routes", g, "scores", mat + "_" + key)
        check(
            z.shape == (96, 2, 10)
            and np.isfinite(z).all()
            and np.all(z[..., 7] >= z[..., 8]),
            "native scores",
        )
        target = np.take_along_axis(z, np.minimum(4, correct - 32)[..., None], axis=2)[
            ..., 0
        ]
        match = correct == z[..., 5]
        lead = target - np.where(match, z[..., 8], z[..., 7])
        check(np.all((lead == 0) | ((lead > 0) == match)), "top score")
        out[key] = np.stack([match, lead, z[..., u + 2] - z[..., u]], axis=-1)
    return out
