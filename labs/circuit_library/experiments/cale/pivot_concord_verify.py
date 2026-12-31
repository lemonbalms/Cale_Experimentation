"""Audit disjoint inputs, exact unexchanged states, matched controls and geometry."""

import re

import numpy as np

from experiments.cale import pivot_alphabet_verify as prior
from experiments.cale import pivot_concord as p
from experiments.cale import pivot_fjord_verify as engine
from experiments.cale import pivot_littoral_verify as earlier
from experiments.cale.causal_stats import check

INPUTS = "pivot-concord-inputs.json"
TOKENS = (
    "0f11ca0ac639d77bb955ba549bda3b727134f5a34de8f02e8d0ab49534e19bb8",
    "642eabd2f2b04692ebb30083c23c36d3e6ebc6430ef88f755419c172b415071d",
    "ea3b7bbd0bd0c80ef0671f1223e3580227b4bd889dcff54c3b96e4b033d26536",
)


def identity(y):
    for a, b in [
        ("six", "restore"),
        ("both", "restore"),
        ("both7", "cut"),
        ("sixOff", "both6"),
    ]:
        check(y[p.arm(a, *p.CORE[0])] == y[p.arm(b, *p.CORE[0])], "unexchanged outputs")


def spectrum(w):
    prior.geometry(w["alphabet"])
    cosine = np.asarray(w["cos2"])
    check(
        cosine.shape == (25,)
        and 1 >= cosine[0]
        and cosine[-1] >= 0
        and (np.diff(cosine) <= 0).all()
        and cosine[11] > cosine[12] > cosine[13]
        and abs(float(np.mean(cosine)) - w["alphabet"]["edits"]["peer"]["overlap"])
        < 1e-10,
        "overlap spectrum",
    )
    ops = w["operators"]
    norms = w["norms"]
    check(
        set(ops) == set(norms) == {*p.prior.STATES, *p.BANDS, "sixOff", "bothOff"}
        and set(w["pieces"]) == {"original6", "original7", "basis6", *p.BANDS}
        and ops["restore"] == w["alphabet"]["projection"]
        and w["pieces"]["original7"] == w["alphabet"]["source"]
        and len(set(ops.values())) == len(ops)
        and all(
            re.fullmatch("[0-9a-f]{64}", v)
            for v in (*ops.values(), *w["pieces"].values())
        )
        and norms["restore"] == 0
        and all(np.isfinite(v) and (k == "restore" or v > 0) for k, v in norms.items())
        and abs(norms["bothOff"] ** 2 - norms["cut"] ** 2 - norms["sixOff"] ** 2) < 1e-7
        and all(
            abs(norms[e] - x["norm"]) < 1e-8 for e, x in w["alphabet"]["edits"].items()
        ),
        "operator integrity",
    )


def validate(row, i, j):
    earlier.changes(row["changed"])
    check(
        row["groupChecks"] == 12
        and row["identicalSplices"] == 8
        and row["pairSplices"] == 24
        and row["checked"] == len(p.NAMES)
        and not row["geometry"]
        and re.fullmatch("[0-9a-f]{64}", row["restored"])
        and all(set(row[r]) == set(p.NAMES) for r in p.READS)
        and row["live"]["native"] == row["fixed"]["native"],
        "arms",
    )
    for r in p.READS:
        identity(row[r])
    m = row["matched"]
    check(set(m) == set(p.MATCHES), "controls")
    for e, v in m.items():
        x = np.asarray(v)
        check(
            x.shape == (16, 64, 3) and np.isfinite(x).all() and (x >= 0).all(),
            "displacement",
        )
        if p.MATCHES[e][0] == "cut":
            check(
                np.array_equal(x[..., 0], np.asarray(m["alignedPeer"])[..., 0]),
                "shared reference",
            )
    engine.check_scores(row, i, j, p)


def load(root=p.ROOT):
    jobs, meta = engine.load(
        root, design=p, inputs=INPUTS, tokens=TOKENS, validate_row=validate
    )
    w = jobs[0][0]["weights"]
    spectrum(w)
    check(
        w["alphabet"]["projection"] == meta["projection"]
        and all(r["weights"] == w for job in jobs for r in job)
        and all(
            job[i]["changed"] == job[i ^ 1]["changed"]
            for job in jobs
            for i in range(0, p.CELLS, 2)
        ),
        "repeated weights and paired prompts",
    )
    meta["weights"] = w
    return jobs, meta
