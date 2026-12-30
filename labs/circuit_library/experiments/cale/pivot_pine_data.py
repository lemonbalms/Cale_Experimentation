"""Check residual measurements, paired donors, native vocabulary and exposure gates."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_fir_data as prev
from experiments.cale import pivot_pine as p
from experiments.cale.causal_stats import check
from experiments.cale.pivot_phrase_report import eligibility

base, D = prev.base, prev.D
numbers = base.numbers


def read(jobs, i, *keys):
    return base.read(jobs, i, *keys, plan=p)


def margin(x, truth):
    correct = np.where(
        truth == 32, x[..., 0], np.where(truth == 34, x[..., 2], x[..., 4])
    )
    return correct - np.where(x[..., 5] == truth, x[..., 8], x[..., 7])


def check_scores(rows, first):
    values = numbers(rows, (len(rows), 64, 9))
    a, b, top, second = np.moveaxis(values[..., 5:], 2, 0)
    ids = values[..., 5:7]
    check(
        (a != b).all()
        and (ids >= 0).all()
        and (ids == np.floor(ids)).all()
        and (top >= second).all(),
        "rank order",
    )
    for j, tok in enumerate((32, 33, 34, 35, first)):
        v = values[..., j]
        check(
            (v == np.where(a == tok, top, np.where(b == tok, second, v))).all()
            and (np.where(a == tok, v == top, v <= second)).all(),
            "top scores",
        )


def verify_endpoint(scores, batch, first):
    x = np.asarray(scores)
    y = np.asarray(batch["letters"])
    check(
        np.array_equal(x[:, :4], y[:, :4])
        and np.array_equal(x[:, 4], y[np.arange(64), first - 32])
        and np.array_equal(x[:, 5:7], batch["top"])
        and np.array_equal(x[:, 7:], batch["values"]),
        "full replay",
    )


def validate_moments(projection, gram):
    s, along, norm, write = projection.T
    check(
        (norm >= 0).all()
        and (write >= 0).all()
        and np.allclose(gram[:, 0, 0], s * s, rtol=1e-10, atol=1e-9)
        and np.max(abs(gram[:, 0, 1:])) < 1e-7
        and np.allclose(gram.sum((1, 2)), norm**2, rtol=1e-10, atol=1e-9)
        and np.allclose(gram[:, 1, 1] + along**2, write**2, rtol=1e-10, atol=1e-9),
        "decomposition",
    )


def validate_movement(row, key, gram, alpha):
    rotation = D.r.validate_gram(row["gram"], (64,))
    wanted, error, axis = numbers(row["rounding"], (64, 3)).T
    actual = np.sqrt(rotation[:, 0, 0])
    if key == "constant":
        expected = np.full(64, 36.0)
        expected_axis = expected
    else:
        mask = p.SUBSETS.index(key) + 1
        idx = [j for j in range(3) if mask & (1 << j)]
        expected = np.sqrt(np.maximum(0, gram[:, idx][:, :, idx].sum((1, 2))))
        expected_axis = alpha if mask & 1 else np.zeros(64)
    check(
        np.allclose(wanted, expected, atol=1e-7, rtol=1e-9)
        and (error >= 0).all()
        and (abs(actual - wanted) <= error + 1e-8).all()
        and (abs(axis - expected_axis) <= error + 1e-8).all()
        and (abs(axis) <= actual + 1e-8).all(),
        "movement",
    )


def validate(row, i):
    check(
        set(row)
        == {
            "axis",
            "matrices",
            "steps",
            "turns",
            "restored",
            "probes",
            "native",
            "scores",
        }
        and tuple(row["scores"]) == p.ARMS
        and tuple(row["steps"]) == tuple(row["turns"]) == ("pulse",)
        and tuple(row["probes"]) == p.DOSES,
        "frame",
    )
    for v in row["scores"].values():
        D.r.base.r.screen.validate(v)
    gram = D.r.validate_gram(row["turns"]["pulse"], (64,))
    req, step = numbers(row["steps"]["pulse"], (64, 2)).T
    check(
        (req == 36).all()
        and (abs(step - 36) <= 1.8).all()
        and (step * step <= gram[:, 0, 0] + 1e-8).all(),
        "pulse dose",
    )
    for k, panel in row["probes"].items():
        check(
            set(panel) == {"projection", "gram", "damaged", *p.CONTEXTS},
            "panel inventory",
        )
        projection = numbers(panel["projection"], (64, 4))
        gram = D.r.validate_gram(panel["gram"], (64,))
        validate_moments(projection, gram)
        if k == "natural":
            check(
                np.array_equal(projection[::2, :2], -projection[1::2, :2])
                and np.array_equal(gram[::2], gram[1::2]),
                "paired changes",
            )
        for mode in p.CONTEXTS:
            check(tuple(panel[mode]) == p.variants(k), "masks")
            for key, cell in panel[mode].items():
                check(
                    set(cell) == {"paths", "gram", "rounding"}
                    and tuple(cell["paths"]) == p.BRANCHES,
                    "path inventory",
                )
                validate_movement(cell, key, gram, projection[:, 0])
                for v in cell["paths"].values():
                    check(
                        set(v) == {"output", "gram", "input_null", "output_null"}
                        and tuple(v["input_null"])
                        == tuple(v["output_null"])
                        == p.SENSES,
                        "control inventory",
                    )
                    D.r.validate_gram(v["gram"], (64,))


def reciprocal(panel):
    # Real donor removal is the opposite insertion under the same attention.
    # Compare corresponding paired rows, never count them as independent.
    for key in p.SUBSETS:
        a, b = (panel[q][key] for q in p.CONTEXTS)
        for path in p.BRANCHES:
            x, y = a["paths"][path], b["paths"][path]
            for k in ["output", "gram"]:
                check(
                    np.array_equal(np.asarray(x[k])[np.arange(64) ^ 1], y[k]),
                    "reciprocal endpoint",
                )
            for s in p.SENSES:
                for k in ("input_null", "output_null"):
                    check(
                        np.array_equal(np.asarray(x[k][s])[np.arange(64) ^ 1], y[k][s]),
                        "reciprocal control",
                    )


def load(root=p.ROOT):
    jobs, meta = base.prior.intake.load(root, p, "pine", 477, validate)
    ref = root / "pivot-larch.json"
    digest = hashlib.sha256(ref.read_bytes()).hexdigest()
    check(digest == p.old.old.old.REFERENCE, "reference")
    prior = json.loads(ref.read_bytes())
    x = jobs[0][0]
    check(
        meta["tokens"] == prev.TOKENS
        and D.r.base.r.digest(x["axis"])
        and set(x["matrices"]) == set(p.MATRICES)
        and all(D.r.base.r.digest(v) for v in x["matrices"].values()),
        "weights and tokens",
    )
    for j, job in enumerate(jobs):
        for i, row in enumerate(job):
            check(
                row["axis"] == x["axis"]
                and row["matrices"] == x["matrices"]
                and row["restored"] == prior["weights"],
                "frozen backbone",
            )
            start = 96 * (i // 8)
            first = np.array(
                [
                    ord(w[0]) - 33
                    for pair in p.pairs()[start + j : start + 96 : 3]
                    for w in pair
                ]
            )
            verify_endpoint(row["native"], row["scores"][p.NATIVE], first)
            verify_endpoint(
                row["probes"]["pulse"]["damaged"], row["scores"]["pulse"], first
            )
            pair = row["probes"]["natural"]
            check(
                np.array_equal(
                    pair["damaged"], np.asarray(row["native"])[np.arange(64) ^ 1]
                ),
                "real donor",
            )
            reciprocal(pair)
            scores = [row["native"]]
            for item in row["probes"].values():
                scores.append(item["damaged"])
                for mode in p.CONTEXTS:
                    for rec in item[mode].values():
                        for v in rec["paths"].values():
                            scores.extend(
                                [
                                    v["output"],
                                    *v["input_null"].values(),
                                    *v["output_null"].values(),
                                ]
                            )
            check_scores(scores, first)
    meta["hashes"][ref.name] = digest
    return jobs, {
        **meta,
        "axis": x["axis"],
        "matrices": x["matrices"],
        "spec": p.spec(),
    }


def context(jobs, i):
    first = np.array(
        [ord(w[0]) - 33 for w, _ in p.pairs()[i // 8 * 96 : i // 8 * 96 + 96]]
    )
    answer = np.broadcast_to([32, 34] if i % 2 else first[:, None], (96, 2))
    scores = read(jobs, i, "native")
    eligible = eligibility({"lead": margin(scores, answer)})
    gram = D.r.turns(read(jobs, i, "turns", "pulse"))["group"]
    return answer, {"baseline": eligible, "pulse": gram}


def geometry(jobs, i, dose, mode, key):
    path = ("probes", dose, mode, key)
    raw = read(jobs, i, *path, "rounding")
    # Columns are the exact norm, the residual size and the realized projection.
    ideal, noise = raw[..., 0], raw[..., 1]
    scale = np.linalg.norm(ideal.reshape(32, 3, 2), axis=0)
    err = np.linalg.norm(noise.reshape(32, 3, 2), axis=0)
    ratio = np.divide(err, scale, out=np.ones_like(err), where=scale > 0)
    return {
        "input": D.r.turns(read(jobs, i, *path, "gram"))["group"],
        "output": {
            q: D.r.turns(read(jobs, i, *path, "paths", q, "gram"))["group"]
            for q in p.BRANCHES
        },
        "error": float(ratio.max()),
        "transfer": bool((ratio <= 0.05).all()),
    }
