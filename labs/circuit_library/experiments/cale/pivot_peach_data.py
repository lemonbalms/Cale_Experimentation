"""Check the signal endpoints, cue carry, raw intervention and fully native read."""

import numpy as np

from experiments.cale import pivot_peach as p
from experiments.cale import pivot_pear_data as pear
from experiments.cale import pivot_plum_data as prior
from experiments.cale.causal_stats import check
from experiments.cale.pivot_beech_data import bf16

TOKENS = [
    "eafa4c0c0c0e8be92237506a54a1555529e00a1b310ab2c5a6ad1ae96d7d70cf",
    "a0f99af000e21bbdba60e25ec8d465ea37a6df0aea90658112c4442ada69324b",
    "2dcd9f880806e64bd2ad229dcf79bb86cef7132fa4ae56bfa5f6802a08c46a60",
]
READERS = pear.READERS
NAMES = {
    "host",
    *(k + "_" + s for k in p.MATRICES for s in ("source", "live", "frozen")),
}
VIEWS = ("rows", *p.NULLS, "precise")


def check_grid(item):
    check(set(item) == {*VIEWS, "gram", "values", "prediction"}, "grid fields")
    vals = prior.numbers(item["values"], (64, 2))
    check(np.array_equal(bf16(vals), vals), "rounded product")
    null = vals[:, 0] == vals[:, 1]
    g = prior.turns.validate_gram(item["gram"], (64,))
    check(not g[null].any(), "no-op displacement")
    pred = prior.numbers(item["prediction"], (64,))
    check(not pred[null].any(), "no-op transport")
    z = {k: prior.numbers(item[k], (64, 9, 2)) for k in VIEWS}
    check(all(np.all(v[null] == v[null, :1]) for v in z.values()), "no-op output")
    for k in p.NULLS:
        check(np.array_equal(z[k][:, 8], z["rows"][:, 8]), "rotation origin")
    return vals


def validate_route(r, i):
    keys = ("own", "opposite", "foreign", *(("cross", "return") if i % 2 else ()))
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
        root, plan=p, key="peach", number=517, validator=validate, tokens=TOKENS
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
        "prediction": take("prediction"),
        **{k: take(k) for k in VIEWS},
    }


def verify_mapping(bank):
    for cue in ("first", "last"):
        opposite = "last" if cue == "first" else "first"
        values = bank[cue]["own"]["values"]
        for name, expected in (
            ("cross", bank[opposite]["own"]["values"]),
            ("opposite", values[:, ::-1]),
            ("foreign", np.roll(values, -3, axis=0)),
        ):
            check(
                np.array_equal(bank[cue][name]["values"], expected),
                "wrong " + name + " pair",
            )
