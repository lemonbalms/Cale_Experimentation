"""Bind the saved experts, exact mounting checks and restoration edges to raw scores."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_olive as p
from experiments.cale import pivot_teak_data as prev
from experiments.cale.causal_stats import check

TOKENS = [
    "04e8880536b98ffb2f29758be611c7f4e0e2c568fb981f2c9e9c8690286b0869",
    "3b61f48e7c89480086ed64cac67c968c727787765105c4b57d231729c59ac99d",
    "0f26a4bae6ddcedd801d5d4e5e6a0081c2d4a4c4a5c40f8b8cb54126284a6e87",
]
UNITS = ("AC", "BD")
turns = prev.turns
numbers = prev.numbers
margin = prev.margin
endpoints = prev.endpoints


def edges():
    out = {"full": ("start", "end")}
    for group in p.SETS:

        def label(k, group=group):
            return k if k in ("start", "end") else group + "." + k

        for effect, (lo, hi) in p.EDGES.items():
            out[label(effect)] = (label(lo), label(hi))
        if group.endswith(("one", "rest")):
            for source in p.SOURCES:
                out[label(source)] = (label(source), "end")
    return out


EDGES = edges()
SCORES = sorted({k for pair in EDGES.values() for k in pair})


def validate_mount(row, native):
    check(
        set(row) == {"states", "last", "scores", "changed", "error", "width", "packed"}
        and type(row["width"]) is int
        and row["width"] > 1000,
        "full decoder",
    )
    flags = [np.asarray(row[k]) for k in ("states", "last", "scores", "changed")]
    check(all(x.shape == (64,) and x.dtype == bool for x in flags), "mount flags")
    state, last, exact, changed = flags
    error = numbers(row["error"], (64,))
    ref = numbers(native, (64, 9))
    test = numbers(row["packed"], (64, 9))
    # The two ids may change with a top-score tie. The sorted scores and
    # each fixed token score still have the complete vector's L-infinity bound.
    diff = abs(test - ref)[:, [0, 1, 2, 3, 4, 7, 8]].max(1)
    unique = (ref[:, 7] > ref[:, 8]) & (test[:, 7] > test[:, 8])
    check(
        (state <= last).all()
        and (last <= exact).all()
        and np.array_equal(exact, error == 0)
        and not (changed & exact).any()
        and np.array_equal(ref[exact], test[exact])
        and (diff <= error + 1e-6).all()
        and np.array_equal(changed[unique], (ref[:, 5] != test[:, 5])[unique]),
        "mount consistency",
    )


def validate(row, i):
    keys = {"axis", "matrices", "restored", "scores", "reader", "down", "native"}
    if i < 8:
        if i % 2:
            keys.add("rank")
            numbers(row["rank"], (512,))
        if i == 7:
            keys.add("norms")
            numbers(row["norms"], (512,))
    else:
        keys.update(("selected", "artifacts", "mounts", "controls", "values"))
        check(
            set(row["values"]) == set(SCORES)
            and row["values"]["end"] == row["native"]
            and set(row["controls"]) == set(EDGES)
            and set(row["mounts"]) == set(UNITS) == set(row["artifacts"]),
            "interventions",
        )
        for c in row["controls"].values():
            check(set(c) == {"gram", *p.NULLS}, "rotations")
            turns.validate_gram(c["gram"], (64,))
        for name, m in row["mounts"].items():
            check(
                set(m) == set(p.MOUNTS)
                and m["cut"]["packed"] == row["values"][name + ".zero"],
                "physical omission",
            )
            for v in m.values():
                validate_mount(v, row["native"])
    check(
        set(row) == keys
        and all(row[k] == v for k, v in prev.prior.FROZEN.items())
        and row["down"] == prev.ORIGINAL["down"]
        and prev.ruler.r.digest(row["reader"])
        and tuple(row["scores"]) == p.ARMS,
        "frame fields",
    )
    for s in row["scores"].values():
        turns.base.r.screen.validate(s)


def rank(jobs):
    norms = jobs[0][7]["norms"]
    ranks = []
    for job in jobs:
        check(job[7]["norms"] == norms, "projection weights")
        ranks.append(
            [sum(x) for x in zip(*(job[i]["rank"] for i in (1, 3, 5, 7)), strict=True)]
        )
    totals = [sum(v) for v in zip(*ranks, strict=True)]
    selected = p.select(totals, norms)
    check(
        all(row["selected"] == selected for job in jobs for row in job[8:]),
        "independent rank",
    )
    return selected, totals, norms


def load(root=p.ROOT):
    jobs, hashes, fold = prev.ruler.load(
        root, p, "olive", 493, "lattice", validate, source_id=406, groups=5
    )
    selected, totals, norms = rank(jobs)
    ref = root / "pivot-larch.json"
    hashes[ref.name] = hashlib.sha256(ref.read_bytes()).hexdigest()
    check(hashes[ref.name] == p.old.old.old.old.old.old.old.REFERENCE, "38 reference")
    weights = json.loads(ref.read_bytes())["weights"]
    artifacts = jobs[0][8]["artifacts"]
    check(
        artifacts["AC"] == p.MODULE and prev.ruler.r.digest(artifacts["BD"]),
        "artifacts",
    )
    width = jobs[0][8]["mounts"]["AC"]["joint"]["width"]
    reader = jobs[0][0]["reader"]
    for j, job in enumerate(jobs):
        source = root / f"pivot-493/olive-{j}.json"
        check(json.loads(source.read_bytes())["tokens"] == TOKENS[j], "tokens")
        for i, row in enumerate(job):
            check(row["restored"] == weights and row["reader"] == reader, "same source")
            start = 96 * (i // 8)
            first = np.array(
                [
                    ord(w[0]) - 33
                    for pair in p.pairs()[start + j : start + 96 : 3]
                    for w in pair
                ]
            )
            prev.prior.prev.verify_endpoint(
                row["native"], row["scores"][p.NATIVE], first
            )
            rows = [row["native"]]
            if i >= 8:
                check(row["artifacts"] == artifacts, "same artifacts")
                rows.extend(row["values"].values())
                rows.extend(c[s] for c in row["controls"].values() for s in p.NULLS)
                for m in row["mounts"].values():
                    for v in m.values():
                        check(v["width"] == width, "decoder size")
                        rows.append(v["packed"])
            prev.prior.prev.check_scores(rows, first)
    return jobs, {
        "hashes": hashes,
        "fold": fold,
        "tokens": TOKENS,
        "spec": p.spec(),
        "selected": selected,
        "ranks": totals,
        "norms": norms,
        "artifacts": artifacts,
        "width": width,
        "reader": reader,
        "down": prev.ORIGINAL["down"],
        **prev.prior.FROZEN,
    }


def read(jobs, i, *path):
    pieces = []
    for job in jobs:
        val = job[i]
        for key in path:
            val = val[key]
        pieces.append(np.asarray(val, dtype=float))
    raw = np.stack(pieces, axis=1).reshape(32, 2, 3, -1).transpose(0, 2, 1, 3)
    values = raw.reshape(96, 2, *pieces[0].shape[1:])
    start = i // 8 * 96
    flip = [a[-1] > b[-1] for a, b in p.pairs()[start : start + 96]]
    values[flip] = values[flip, ::-1]
    return values


def geometry(jobs, i):
    truth = endpoints(p.pairs(), i)
    base = prev.prior.prev.eligibility({"lead": margin(read(jobs, i, "native"), truth)})
    controls = {
        k: turns.turns(read(jobs, i, "controls", k, "gram"))["group"] for k in EDGES
    }
    return truth, {"baseline": base, "controls": controls}
