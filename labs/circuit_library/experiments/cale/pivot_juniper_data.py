"""Verify the frame inventory and align worker outputs to the paired prompts."""

import hashlib
import json
from unittest.mock import patch

import numpy as np

from experiments.cale import lab_plan
from experiments.cale import pivot_juniper as p
from experiments.cale import pivot_larch_data as prev
from experiments.cale.causal_stats import check

d = prev.d
TOKENS = [
    "5a04c099e45630a533b992a1e370faf79ecba207f0d65edad5f97b643a169069",
    "00b20ec5b29e87c2db6054720417e2b0c8902b651c52aab54d107fffa4ab2625",
    "721cfc59df4b1a4a56c0c9f8037b0cfb117e7110fa3b34b726a9acb04329a148",
]
BASE = {"steps", "grams", "scores", "values", "restored", "readout", "calibration"}


def bank(row, k):
    return row["readout"][k]["native" if k == p.NATIVE else "live"]


def validate(row, i):
    extras = {"screen"} if i < 8 else {"channels", "selected"} if i < 16 else set()
    check(set(row) == BASE | {"matrices", "alphabet"} | extras, "panel inventory")
    d.validate({k: v for k, v in row.items() if k in BASE}, i)
    hashes = row["matrices"]
    check(
        set(hashes) == {"gate_proj", "up_proj", "down_proj", "shared_expert_gate"}
        and all(d.r.base.r.digest(h) for h in hashes.values()),
        "MLP evidence",
    )
    letters = row["alphabet"]
    check(set(letters) == {p.NATIVE, "pulse"}, "alphabet sources")
    for k, raw in letters.items():
        x = d.a.score(raw, (), 26)
        y = np.asarray(bank(row, k)["original"])
        check(
            np.array_equal(
                x[:, [0, 1, 2, 3, 26, 27, 28, 29]], y[:, [0, 1, 2, 3, 5, 6, 7, 8]]
            ),
            "alphabet values",
        )
    if i < 8:
        check(set(row["screen"]) == {"open", "remove"}, "screen endpoints")
        d.numbers(list(row["screen"].values()), (2, 512))
    if not 8 <= i < 16:
        return
    check(tuple(row["channels"]) == p.PATHS, "edge selection")
    base = bank(row, p.NATIVE)
    expected = np.stack(
        [np.asarray(base[k])[:, 2] for k in ("original", *p.EDITS)], axis=1
    )
    for path in row["channels"].values():
        check(tuple(path) == p.SOURCES, "source treatments")
        for treatment in path.values():
            check(
                set(treatment) == {"scores", "rotations"}
                and tuple(treatment["scores"]) == p.CELLS
                and tuple(treatment["rotations"]) == p.PICKS,
                "crossing inventory",
            )
            y = d.numbers(list(treatment["scores"].values()), (len(p.CELLS), 64, 4))
            check(np.array_equal(y[0], expected), "baseline scores")
            for gram in treatment["rotations"].values():
                d.r.validate_gram(gram, (64,))


def load(root=p.ROOT):
    jobs, meta = prev.prior.intake.load(root, p, "juniper", 465, validate)
    raw = (root / "pivot-larch.json").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == p.REFERENCE, "prior archive")
    ref = json.loads(raw)
    info = ref["calibration"]
    check(
        hashlib.sha256((json.dumps(info, indent=2) + "\n").encode()).hexdigest()
        == p.CAL,
        "frozen calibration",
    )
    check(
        meta["tokens"] == TOKENS and set(meta["tokens"]).isdisjoint(ref["tokens"]),
        "token digests",
    )
    matrices = jobs[0][0]["matrices"]
    selection = p.select([[row["screen"] for row in job[:8]] for job in jobs])
    ident = lab_plan.digest(selection)
    for job in jobs:
        for i, row in enumerate(job):
            check(
                row["calibration"] == info
                and row["restored"] == ref["weights"]
                and row["matrices"] == matrices,
                "common weights",
            )
            if 8 <= i < 16:
                check(row["selected"] == ident, "sealed discovery")
    meta["hashes"]["pivot-larch.json"] = p.REFERENCE
    return jobs, {
        **meta,
        "spec": p.spec(),
        "matrices": matrices,
        "selection": selection,
        "selected": ident,
        "calibration": info,
        "weights": ref["weights"],
        "geometry": d.geometry(info),
    }


def read(jobs, i, fn):
    pieces = []
    for job in jobs:
        v = np.asarray(fn(job[i]))
        pieces.append(v.reshape(32, 2, *v.shape[1:]))
    out = d.r.base.order(pieces)
    start = 96 * (i // 8)
    flip = [x[-1] != "A" for x, _ in p.pairs()[start : start + 96]]
    out[flip] = out[flip, ::-1]
    return out


def confirm(jobs, i):
    check(8 <= i < 16 and d.p.PANELS[1] == "AC", "confirmation frame")
    pairs = p.pairs()
    with patch.object(d.p, "pairs", lambda: pairs):
        frame = d.align(jobs, i)
    frame["channels"] = {}
    for path in p.PATHS:
        arms = {}
        for k in p.SOURCES:

            def col(fn, path=path, k=k):
                return read(jobs, i, lambda v: fn(v["channels"][path][k]))

            scores = col(lambda a: np.stack(list(a["scores"].values()), axis=1))
            arms[k] = {
                "scores": scores[:, 1],
                "geometry": {
                    key: d.r.turns(col(lambda a, key=key: a["rotations"][key]))
                    for key in p.PICKS
                }
                if k in p.SWAPS
                else {},
            }
        frame["channels"][path] = arms
    return frame
