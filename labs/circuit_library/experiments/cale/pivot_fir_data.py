"""Authenticate the new panels, BF16 inputs, scores and endpoint restorations."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_beech_data as base
from experiments.cale import pivot_fir as p
from experiments.cale.causal_stats import check

TOKENS = [
    "8b7f13e27256fc64f5c9036137a448a445f884ab6b156eb9e9d5e7ee005b668c",
    "5380ac23ef80877f3b6d45bf32e80148e95284279efb151d4756b9941116991b",
    "e75498c2ea04f0d76c690ea85d1905d60e889ab51ab98b4da1dcf8abe1b951c0",
]
D = base.d
SIDE = ("self", "other")
CELLS = tuple(b + "." + f for b, f in p.CELLS)
PAIRS = tuple(q + "." + k for q in SIDE for k in p.SOURCES)


def read(jobs, i, *keys):
    return base.read(jobs, i, *keys, plan=p)


def starting(x, y, d, a):
    return {
        "self": x,
        "other": y,
        "direct": d,
        "attention": a,
        "act": np.stack((y[..., 0], x[..., 1]), -1),
        "up": np.stack((x[..., 0], y[..., 1]), -1),
    }


def multiply(x):
    return base.bf16(x[..., 0] * x[..., 1])


def changed(item, x, delta):
    active = base.numbers(item["inputs"], (64, 2, 2))
    product = base.numbers(item["product"], (64, 2))
    check(
        np.array_equal(active, base.bf16(x + delta))
        and np.array_equal(product, multiply(active)),
        "BF16 change or product",
    )


def verify_pair(row, twin):
    x, y = [np.array(t["operands"])[..., :2] for t in (row, twin)]
    d, a = (np.array(row["bases"][k])[..., :2] for k in ("direct", "attention"))
    check(
        row["bases"]["direct"] == twin["bases"]["attention"]
        and row["bases"]["attention"] == twin["bases"]["direct"],
        "reciprocal edges",
    )
    b = starting(x, y, d, a)
    for q, t in zip(SIDE, (row, twin), strict=True):
        for k in p.SOURCES:
            delta = np.asarray(t["changes"][k])[..., :2] - b[q]
            for name in CELLS:
                changed(row["cells"][name][q + "." + k], b[name.split(".")[0]], delta)


def validate(row, i):
    check(
        set(row)
        == {
            "steps",
            "restored",
            "turns",
            "scores",
            "native",
            "operands",
            "bases",
            "changes",
            "cells",
            "repair",
            "matrices",
            "calibration",
            "columns",
        }
        and tuple(row["scores"]) == p.ARMS
        and tuple(row["cells"]) == CELLS
        and tuple(row["repair"]) == tuple(row["changes"]) == p.SOURCES
        and tuple(row["bases"]) == ("direct", "attention")
        and tuple(row["turns"]) == tuple(row["steps"]) == ("pulse",),
        "frame inventory",
    )
    for score in row["scores"].values():
        D.r.base.r.screen.validate(score)
    for item in (row["operands"], *row["bases"].values(), *row["changes"].values()):
        base.check_operands(item)
    base.numbers(row["columns"], (2, 2))
    g = D.r.validate_gram(row["turns"]["pulse"], (64,))
    request, actual = base.numbers(row["steps"]["pulse"], (64, 2)).T
    check(
        (request == 36).all()
        and (abs(actual - 36) <= 1.8).all()
        and (actual**2 <= g[:, 0, 0] + 1e-8).all(),
        "dose",
    )
    rows = [row["native"]]

    def endpoint(z, rot, product):
        fields = {"logits"}
        if product:
            fields.update(("inputs", "product"))
        if rot:
            fields.update(("gram", "rotated"))
            D.r.validate_gram(z["gram"], (64,))
            check(tuple(z["rotated"]) == ("plus", "minus"), "both nulls")
            rows.extend(z["rotated"].values())
        check(set(z) == fields, "score layout")
        rows.append(z["logits"])

    for name, entry in row["cells"].items():
        check(tuple(entry) == ("base", *PAIRS), "missing change")
        if name.startswith("self."):
            check(entry["base"] == row["native"], "unpatched origin")
        rows.append(entry["base"])
        for q in PAIRS:
            endpoint(entry[q], q.endswith(".pulse"), True)
    for k, grid in row["repair"].items():
        check(
            tuple(grid) == p.REPAIR and grid["z3m3"]["logits"] == row["native"],
            "full decoder recovery",
        )
        for arm, z in grid.items():
            endpoint(z, k == "pulse" and arm != "z0m0", False)
    base.prior.compact(rows, len(rows))


def load(root=p.ROOT):
    jobs, meta = base.prior.intake.load(root, p, "fir", 473, validate)
    ref = root / "pivot-larch.json"
    checksum = hashlib.sha256(ref.read_bytes()).hexdigest()
    check(checksum == p.old.old.REFERENCE, "reference checksum")
    orig = json.loads(ref.read_bytes())
    info = orig["calibration"]
    mats = jobs[0][0]["matrices"]
    cols = jobs[0][0]["columns"]
    check(
        meta["tokens"] == TOKENS
        and set(TOKENS).isdisjoint(base.TOKENS)
        and set(mats) == {"gate_proj", "up_proj", "down_proj", "shared_expert_gate"}
        and all(D.r.base.r.digest(v) for v in mats.values())
        and hashlib.sha256((json.dumps(info, indent=2) + "\n").encode()).hexdigest()
        == p.CAL,
        "model and input identifiers",
    )
    for j, job in enumerate(jobs):
        for i, row in enumerate(job):
            check(
                row["calibration"] == info
                and row["matrices"] == mats
                and row["columns"] == cols
                and row["restored"] == orig["weights"],
                "frozen parameters",
            )
            start = 96 * (i // 8)
            first = np.array(
                [
                    ord(w[0]) - 33
                    for pair in p.pairs()[start + j : start + 96 : 3]
                    for w in pair
                ]
            )
            base.compare(row["native"], row["scores"][p.NATIVE], first)
            for k in p.SOURCES:
                base.compare(
                    row["repair"][k]["z0m0"]["logits"], row["scores"][k], first
                )
            verify_pair(row, job[i ^ 1])
    meta["hashes"][ref.name] = checksum
    return jobs, {
        **meta,
        "spec": p.spec(),
        "columns": cols,
        "matrices": mats,
        "geometry": D.geometry(info),
        "weights": orig["weights"],
    }


def context(jobs, i):
    truth, report = base.context(jobs, i, p)
    report["input"] = D.r.turns(read(jobs, i, "turns", "pulse"))
    steps = read(jobs, i, "steps", "pulse")
    report["dose"] = base.pooled_error(steps[..., 0], steps[..., 1])
    report["valid"] &= report["input"]["group"]["matched"] and report["dose"]["matched"]
    return truth, report


def baselines(jobs, i):
    return starting(
        *(
            read(jobs, j, *path)[..., :2]
            for j, path in (
                (i, ("operands",)),
                (i ^ 1, ("operands",)),
                (i, ("bases", "direct")),
                (i, ("bases", "attention")),
            )
        )
    )


def transfer(start, donor, changed, moved, factor):
    target = changed - donor
    realized = moved - start
    indices = [p.IDS.index(j) for j in p.old.MASKS[factor]]
    return base.pooled_error(target[..., indices, :], realized[..., indices, :])
