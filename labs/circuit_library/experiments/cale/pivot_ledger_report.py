"""Rank writers by the minimum J-side gate displacement across discovery cells."""

import json

import numpy as np

from experiments.cale import pivot_ferry_report as prev
from experiments.cale import pivot_ledger as p
from experiments.cale import preflight
from experiments.cale.causal_stats import check


def rank(data, layout):
    reference = dict.fromkeys(p.WRITES)
    summary = {}
    for j, k in enumerate(p.WRITES):
        values = [data[case]["J"]["ratio"][j] for case in layout]
        reference[k] = values
        summary[k] = {"min": min(values), "ratios": values}
    return p.best(reference), summary


def validate(row, source):
    n = len(p.WRITES)
    sq = prev.r.numbers(row["energy"], (64,), True)
    dot = prev.r.numbers(row["signed"], (n, 64))
    motion = prev.r.numbers(row["changed"], (n, 64), True)
    prev.r.numbers(row["step"], (n, 64), True)
    check(
        np.array_equal(sq, [x[0] for x in source["movement"]["clean"]]), "clean energy"
    )
    check(np.allclose(dot**2, motion * sq[None], atol=0, rtol=1e-6), "scalar identity")


def main(root=p.ROOT):
    check(preflight.read(root / "pivot-ledger-inputs.json") == p.spec(), "freeze")
    hashes, previous, _ = prev.load(root)
    rows = []
    for j in range(3):
        job = prev.r.screen.raw.read(root / f"pivot-385/ledger-{j}.json", hashes)
        check(
            job["job"] == j
            and job["spec"] == p.spec()
            and job["replay"] is True
            and job["prior"] == hashes[f"pivot-384/ferry-{j}.json"]
            and job["tokens"]
            == preflight.read(root / f"pivot-384/ferry-{j}.json")["tokens"]
            and len(job["rows"]) == 6,
            "worker",
        )
        for row, orig in zip(job["rows"], previous[j], strict=True):
            validate(row, orig)
        rows.append(job["rows"])
    data = {}
    layout = []
    for index, batch in enumerate(p.f.layout(0)):
        panel = batch["panel"]
        key = panel + "." + batch["frame"]
        if batch["frame"] != "first":
            layout.append(key)
        data[key] = {}
        words = [s for j in range(3) for s in p.f.layout(j)[index]["words"]]

        def read(name, i=index):
            return np.concatenate(
                [np.atleast_2d(rows[j][i][name]) for j in range(3)], axis=1
            )

        for end in panel:
            indices = np.array([w.endswith(end) for w in words])
            energy = read("energy")[0, indices].sum()
            check(indices.sum() == 96 and energy > 0, "panel")
            data[key][end] = {
                "energy": float(energy),
                "ratio": (read("signed")[:, indices].sum(1) / energy).tolist(),
                "movement": (read("changed")[:, indices].sum(1) / energy).tolist(),
                "step": read("step")[:, indices].mean(1).tolist(),
            }
    chosen, summary = rank(data, layout)
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "selection": chosen,
        "order": layout,
        "writes": summary,
        "data": data,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
