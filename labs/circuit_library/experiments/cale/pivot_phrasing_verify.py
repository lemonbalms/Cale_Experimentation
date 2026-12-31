"""Bind all 12 shards to real tokenizer outputs and check independent readouts."""

import re
from functools import partial

import numpy as np

from experiments.cale import pivot_fjord_verify as engine
from experiments.cale import pivot_littoral_verify as inputs
from experiments.cale import pivot_phrasing as p
from experiments.cale.causal_stats import check

TOKENS = [
    [
        "55e1fed2c70a43f2232887a4f32e1a96ca8e4e04f3d43011e78a8fa845547d5c",
        "b3da314d45883fa2c2e53007fecb1f3fc6ffaff9b28a61dbfae8e4dbe2d80d12",
        "d5b42a23b49f3133023c4a179a05ae4d4f6e51ebfe5b7876f7e6f4a7b0d23ab4",
    ],
    [
        "e3affccae3521b5f6946c141263aaceb78afa31d359c149afd73ead2679a2803",
        "29d8161aaedd9a813ddcf8a30c6057b28603eda7697c9ab7fa0df4e0b2c46eb7",
        "03b90c34fb85153dd98e91a2127003b2e4b0c262accc3dbefb1d494b55c02035",
    ],
    [
        "08a8df4e3a32b97fa1b99740712d1cad992d58912df368172a88a3c4a351dd1c",
        "aa49f25ae13ba55b0850a0cdf91e459329e7d36c813c76ab3c8027c0ad10a768",
        "008e6987415019052c06635c5a3398df434ac993742e1ed04bf935aea4232cd1",
    ],
    [
        "54b4f7a972d2f7c0c7496f750e9a44bf523f235cbc5bb1fe15e4227b7cafff4c",
        "4c53e21775e07a2cf372c95d2bfc39d16667ec9cf348ce83e32c03c967205844",
        "6235deb37f785fbc659e5e355d5a8f69ec9573afb2688fdc9fc6b92c2b51ea78",
    ],
]
LABELS = [p.CORNERS.index(x) for x in p.CONDITIONS.values()]


def signals(row, i, j, part):
    post = np.asarray(row["post"])
    codes = np.asarray(row["signals"])
    check(
        post.shape == (len(p.CORNERS), 64)
        and codes.shape == (8, 64, 26)
        and np.isfinite(post).all()
        and np.isfinite(codes).all()
        and np.max(np.abs(codes.sum(2))) < 1e-7,
        "signals",
    )
    target = [ord(w[p.position(i)]) - 65 for pair in part.words(i)[j::3] for w in pair]
    rival = [ord(c) - 65 for pair in part.rival(i)[j::3] for c in pair]
    expected = codes[:, np.arange(64), target] - codes[:, np.arange(64), rival]
    check(np.allclose(expected, post[LABELS], atol=1e-9, rtol=0), "post gap")


def validate(row, i, j, *, part):
    check(
        row["checked"] == len(p.NAMES)
        and not row["geometry"]
        and all(set(row[k]) == set(p.NAMES) for k in p.READS)
        and row["live"]["native"] == row["fixed"]["native"]
        and re.fullmatch("[a-f0-9]{64}", row["restored"]),
        "arms",
    )
    engine.check_scores(row, i, j, part)
    inputs.changes(row["changed"])
    check(
        row["groupChecks"] == 12
        and row["pairSplices"] == 24
        and row["identicalSplices"] == 8,
        "KV checks",
    )
    signals(row, i, j, part)
    check(set(row["dose"]) == {"matchQ", "matchL"}, "dose keys")
    for size in row["dose"].values():
        x = np.asarray(size)
        check(
            x.shape == (64, 3)
            and np.isfinite(x).all()
            and (x >= 0).all()
            and np.array_equal(x[:, 0], np.asarray(row["dose"]["matchQ"])[:, 0]),
            "dose",
        )


def load(j, root=p.ROOT):
    part = p.Shard(j)
    jobs, meta = engine.load(
        root,
        design=part,
        inputs=part.inputs,
        tokens=TOKENS[j],
        validate_row=partial(validate, part=part),
    )
    axes = jobs[0][0]["axes"]
    check(
        set(axes) == {"6", "7", "basis6", "basis7", "letters", "projection"}
        and all(re.fullmatch("[a-f0-9]{64}", v) for v in axes.values())
        and axes["projection"] == meta["projection"],
        "head axes",
    )
    for rows in jobs:
        for i, row in enumerate(rows):
            check(
                row["axes"] == axes and row["changed"] == rows[i ^ 1]["changed"],
                "inputs",
            )
            other = rows[i ^ 1]
            # A complete donor with its gate must be the natural opposite-cue
            # output. Equal-end questions keep their orientation.
            direction = 1 if part.indices(i)[1] == 1 else -1
            check(
                np.allclose(
                    row["post"][p.CORNERS.index((1, 1, "all", "all"))],
                    direction * np.asarray(other["post"][0]),
                    rtol=0,
                    atol=1e-9,
                ),
                "paired natural replay",
            )
    return jobs, dict(meta, axes=axes)


def sealed(docs):
    check(
        len(docs) == 4 and [d["spec"]["block"] for d in docs] == list(range(4)),
        "four ordered shards",
    )
    for k in ("ranking", "packs", "axes", "projection", "factors"):
        check(all(r[k] == docs[0][k] for r in docs), "shared constants")
    check(
        len({x for d in docs for x in d["hashes"].values()}) == 24
        and len({d["spec"]["pairs"] for d in docs}) == 1,
        "unique sources",
    )
