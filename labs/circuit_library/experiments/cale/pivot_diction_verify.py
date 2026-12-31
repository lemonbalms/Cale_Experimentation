"""Reconcile input hashes, complementary head transplants and frozen runner IDs."""

import json
import re
from functools import partial

import numpy as np

from experiments.cale import pivot_diction as p
from experiments.cale import pivot_fjord_verify as engine
from experiments.cale.causal_stats import check

TOKENS = [
    [
        "62565b16e82d22d6e870be40328472aa863e85972b2250a8dc165c2a0769bcb6",
        "28bfd2300c55dc1a3fa123813c6ff549328212f1493d6632326424a260712726",
        "b5161a2a06826b28aabdd6015d7701a4321d9b69b7843d7d2acb03ba816cf79a",
    ],
    [
        "847ee88d2560e56475289629650bf1a16a012d88842e4276f8502f93cc871bf8",
        "abdd95fd407f524d3b02df8a829ece8fcdbe3f0d0573eb97152cd65f9edd15af",
        "b8b6244dbc5c8efefa836a5a22ec92264eac2dce11381eb8558a5705d6d47cbc",
    ],
]
INDEX = {k: i for i, k in enumerate(p.NAMES)}
OTHER = [INDEX[p.arm(p.complement(m), k)] for m in p.MASKS for k in p.OPTIONS]


def runner(y, logits, ids):
    check(logits.shape == y.shape[:2] and np.isfinite(logits).all(), "runner shape")
    frozen = y[0, :, 3]
    for j, key in enumerate((y[:, :, 2], y[:, :, 3], ids[0], ids[1])):
        same = key == frozen
        check(np.all(~same | (logits == y[:, :, (4, 5, 0, 1)[j]])), "fixed ID score")
    check(
        np.all(logits <= np.where(y[:, :, 2] == frozen, y[:, :, 4], y[:, :, 5])),
        "runner bound",
    )


def validate(row, i, j, *, part):
    check(
        row["checked"] == len(p.NAMES)
        and row["relative"] == i % 4
        and not row["geometry"]
        and all(set(row[r]) == set(p.NAMES) for r in p.READS)
        and row["live"]["native"] == row["fixed"]["native"]
        and row["liveTied"] == row["fixedTied"]
        and re.fullmatch("[0-9a-f]{64}", row["restored"]),
        "arms",
    )
    post = np.asarray(row["post"])
    check(post.shape == (len(p.NAMES), 64) and np.isfinite(post).all(), "post head")
    engine.check_scores(row, i, j, part)
    ids = np.asarray(
        [
            [
                ord(w[part.position(i)]) - 33
                for pair in part.words(i)[j::3]
                for w in pair
            ],
            [ord(w) - 33 for pair in part.rival(i)[j::3] for w in pair],
        ]
    )
    for read in p.READS:
        tied = row[read + "Tied"]
        check(len(tied) == 64 and all(type(x) is bool for x in tied), "ties")
        runner(
            np.array([row[read][k] for k in p.NAMES]),
            np.asarray(row[read + "Runner"]),
            ids,
        )


def check_probe(probe):
    x = np.asarray(probe)
    check(
        x.shape == (36 * 12, 2, 2, len(p.WATCH))
        and np.isfinite(x).all()
        and (x >= 0).all(),
        "probe",
    )
    count = x[:, :, 0]
    check(
        (count <= 32).all()
        and (count % 1 == 0).all()
        and np.array_equal(count > 0, x[:, :, 1] > 0),
        "distance",
    )
    check(
        not x[:, :, :, 0].any()
        and not x[:12, :, :, 2:].any()
        and (count[:12, :, 1] == 32).all(),
        "upstream mutation",
    )
    return x.reshape(36, 12, 2, 2, len(p.WATCH))


def load(j, root=p.ROOT):
    part = p.Shard(j)
    jobs, meta = engine.load(
        root,
        design=part,
        inputs=part.inputs,
        tokens=TOKENS[j],
        validate_row=partial(validate, part=part),
    )
    probes = []
    for job, rows in enumerate(jobs):
        for i, row in enumerate(rows):
            check(
                np.array_equal(
                    np.asarray(row["post"])[: len(OTHER)],
                    np.asarray(rows[i ^ 2]["post"])[OTHER],
                ),
                "reciprocal projection",
            )
        x = json.loads((root / f"pivot-{698 + j}" / f"prefix-{job}.json").read_bytes())
        probes.append(check_probe(x["probe"]))
    return jobs, meta, sum(probes)
