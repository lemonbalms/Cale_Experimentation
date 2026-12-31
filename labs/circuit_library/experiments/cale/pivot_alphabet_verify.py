"""Bind each column edit to the prior complete replay, including all shared scores."""

import json
import re

import numpy as np

from experiments.cale import lab_plan
from experiments.cale import pivot_alphabet as p
from experiments.cale import pivot_fjord_verify as engine
from experiments.cale import pivot_newline_verify as parent
from experiments.cale.causal_stats import check


def geometry(meta):
    edits = meta["edits"]
    check(
        set(edits) == {"cut", *p.CONTROLS}
        and meta["plan"] == lab_plan.digest(p.PLAN)
        and all(
            re.fullmatch("[0-9a-f]{64}", meta[k])
            for k in ("letters", "source", "basis", "kept", "projection")
        )
        and 0 <= meta["onlyError"] < 0.02
        and 0 <= meta["residual"] < 0.02,
        "operator",
    )
    for k, d in edits.items():
        check(
            0 <= d["overlap"] <= 1 + 1e-8
            and 0 < d["norm"] < np.inf
            and re.fullmatch("[0-9a-f]{64}", d["hash"])
            and (d["scale"] == 1 if k != "scaled" else 0 < d["scale"] < np.inf),
            "edit",
        )
    check(
        abs(edits["cut"]["overlap"] - 1) < 1e-8
        and edits["shift"]["overlap"] == edits["scaled"]["overlap"]
        and abs(edits["scaled"]["norm"] / edits["cut"]["norm"] - 1) < 0.01,
        "matched norm",
    )


def reference(row, prior):
    check(
        row["checked"] == len(p.NAMES)
        and not row["geometry"]
        and row["restored"] == prior["restored"],
        "unchanged suffix",
    )
    for s in p.READS:
        check(
            set(row[s]) == set(p.NAMES)
            and all(
                row[s][name] == prior[s][name] for name in p.NAMES[: len(p.CORNERS)]
            ),
            "restored corners",
        )
    d = row["perturb"]
    check(
        set(d) == set(p.STATES)
        and all(
            len(v) == 64 and np.isfinite(v).all() and min(v) >= 0 for v in d.values()
        )
        and not any(d["restore"]),
        "activation dose",
    )


def load(root=p.ROOT):
    jobs, meta = parent.load(root)
    reference_plan = json.loads((root / "pivot-alphabet-inputs.json").read_bytes())
    check(
        reference_plan
        == {
            "source": p.spec()["plan"],
            "plan": lab_plan.digest(p.PLAN),
            "names": lab_plan.digest(p.NAMES),
        },
        "plan",
    )

    def validate(row, i, j):
        reference(row, jobs[j][i])
        engine.check_scores(row, i, j, p)

    new, doc = engine.load(
        root,
        design=p,
        inputs=parent.INPUTS,
        tokens=parent.TOKENS,
        validate_row=validate,
    )
    operators = new[0][0]["alphabet"]
    geometry(operators)
    check(
        all(row["alphabet"] == operators for job in new for row in job)
        and operators["projection"] == doc["projection"]
        and all(doc[k] == v for k, v in meta.items() if k != "hashes")
        and all(
            doc["hashes"][f"prefix-{j}.json"] == meta["hashes"][f"prefix-{j}.json"]
            for j in range(3)
        ),
        "same operators and sources",
    )
    doc.update(parent=meta["hashes"], alphabet=operators, protocol=reference_plan)
    return new, doc
