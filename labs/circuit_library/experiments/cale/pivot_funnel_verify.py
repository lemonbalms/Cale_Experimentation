"""Validate prompt order, all selected logits and the historical replay."""

import json

import numpy as np

from experiments.cale import pivot_crossroads_report as old
from experiments.cale import pivot_funnel as p
from experiments.cale.causal_stats import check

TOKENS = (
    "a2982638af720d19a780d09d98f406da2951090a5e2ca77f4a23a3d828fbc428",
    "209646d3e7938324e931bccc0bb5b2cc021b614bd825d94664208303ee294309",
    "215254aaa85e0b8aee888c937988644105874e620e787357fa195e7182110b9b",
)
COMMON = {
    "native": "native",
    "late.source": "late.source",
    "late.all": "late.all",
    "late.allOff": "late.allOff",
    "late.38AttStop": "late.sourceAtt",
    "late.38MlpStop": "late.sourceMlp",
}


def scores(row, expected, names, word):
    a = np.asarray(row["scores"])
    check(
        old.verify.old.valid(row["nativeHash"])
        and row["ids"] == expected.tolist()
        and a.shape == (len(names), 64, 16)
        and np.isfinite(a).all(),
        "input and scores",
    )
    old.verify.scores(a[..., :9], expected, names)
    r = np.asarray(row["rivals"])
    tie = np.asarray(row["rivalTies"])
    check(
        r.shape == (64, 2)
        and r.dtype.kind in "iu"
        and (r >= 0).all()
        and (r < 10**6).all()
        and (r != expected[:, :1]).all()
        and tie.shape == (64,)
        and tie.dtype.kind == "b",
        "competitors",
    )
    n = a[0]
    wins = n[:, 3] == expected[:, 0]
    check(
        (n[:, 9 + word] == np.where(wins, n[:, 6], n[:, 5])).all()
        and (
            tie
            | (n[:, 5] == n[:, 6])
            | (r[:, word] == np.where(wins, n[:, 4], n[:, 3]))
        ).all(),
        "native rival",
    )
    selected = a[..., [0, 1, 2, 9, 10]]
    check(
        (np.abs(selected - a[..., 11:]) <= 0.004 * np.abs(a[..., 11:]) + 0.001).all(),
        "readout precision",
    )
    ids = np.column_stack((expected, r))
    for j in (3, 4):
        token = ids[:, j]
        v = selected[..., j]
        check(
            np.where(a[..., 3] == token, v == a[..., 5], v <= a[..., 6]).all()
            and ((a[..., 4] != token) | (v == a[..., 6])).all(),
            "competitor rank",
        )
        for k in range(j):
            check(
                (
                    (token != ids[:, k])
                    | ((v == selected[..., k]) & (a[..., 11 + j] == a[..., 11 + k]))
                ).all(),
                "alias",
            )
    return a


def compare(row, before):
    check(
        all(row[k] == before[k] for k in ("ids", "rivals", "rivalTies", "nativeHash")),
        "historical identity",
    )
    for k, prior in COMMON.items():
        values = np.asarray(row["scores"][p.OLD.index(k)])
        check(
            np.array_equal(values[:, :11], before["scores"][p.prev.ARMS.index(prior)]),
            "historical scores",
        )


def validate(root, job):
    raw = (root / f"pivot-720/chain-{job}.json").read_bytes()
    x = json.loads(raw)
    parent, sha = old.validate(root, job)
    doc = json.loads((root / "pivot-crossroads.json").read_bytes())
    check(
        x["job"] == job
        and x["tokens"] == TOKENS[job]
        and doc["sources"][job] == sha
        and x["spec"]
        == p.spec()
        == json.loads((root / "pivot-funnel-inputs.json").read_bytes())
        and all(
            x[k] == parent[k]
            for k in ("prior", "weights", "projection", "source", "factors")
        )
        and len(x["fold"]) == x["undo_layers"] == x["permutation_layers"] == 40
        and len(x["rows"]) == p.CELLS,
        "anchors",
    )
    for i, (calls, whole, samples, fallback) in enumerate(x["fold"]):
        check(
            calls == p.CALLS[i]
            and whole == 1
            and samples == calls - 1
            and 0 <= fallback <= calls,
            "expert checks",
        )
    for i, row in enumerate(x["rows"]):
        replay = i >= len(p.ROWS)
        j = p.REPEAT[i - len(p.ROWS)] if replay else i
        ctx, n = p.ROWS[j]
        part = (p.prev.Panel if replay else p.Panel)(ctx)
        scores(
            row,
            old.verify.labels(part, n, job),
            p.OLD if replay else p.ARMS,
            (n // 2) % 2,
        )
        check(
            row["rivals"] == x["rows"][i ^ (1 if replay else 2)]["rivals"],
            "same competitor",
        )
        if replay:
            compare(row, parent["rows"][j])
    return x, old.verify.old.sha(raw), sha


def arrange(jobs):
    fresh = np.array([[r["scores"] for r in j["rows"][:32]] for j in jobs])
    repeated = np.array([[r["scores"] for r in j["rows"][32:]] for j in jobs])
    # Preserve stem = 96 * block + 3 * pair number + job. Keep old rows apart.
    return (
        fresh.reshape(3, 2, 2, 2, 2, 2, len(p.ARMS), 32, 2, 16)
        .transpose(1, 6, 2, 7, 0, 3, 5, 8, 4, 9)
        .reshape(2, len(p.ARMS), 192, 2, 2, 2, 2, 16),
        repeated.reshape(3, 2, 2, 2, len(p.OLD), 32, 2, 16)
        .transpose(4, 1, 5, 0, 2, 6, 3, 7)
        .reshape(len(p.OLD), 192, 2, 1, 2, 2, 16),
    )
