"""Verify the screen, held-out records and parameter geometry before inference."""

import hashlib
import json
import re

import numpy as np

from experiments.cale import pivot_palm as p
from experiments.cale import pivot_yew_data as y
from experiments.cale.causal_stats import check

TOKENS = [
    "84785fde6bcee8985f47f10ba743a849ab0ace9896a47938ee40d23d5e962fba",
    "c55cc4a679f843029d0af43f8cec6af6b378c92d35738be779d56770bcb55dcb",
    "073f56c3563d2eb973012f076adbd6e13424c3dcf0f136348ff321244a65f098",
]
REPLAY = [
    "926d842b5f4f96e891057bb81371bcb7b619dcbd5b14c2f8684883f27fbdd4e3",
    "48f83403445c66d0ba5398f4ce4dd48eccd2ee271ac73fa2f147c63c9ad6cc75",
    "46ffc9329cfa0fa93e78722d20ee64c6e4ae67d9c0d69819a641fc7161380321",
]
EDIT_KEYS = {
    f"{d}.{j}.{k}.{a}"
    for d in p.DIRECT
    for j in range(2)
    for k in p.BANKS
    for a in p.EDITS
}
turns = y.rotate


def read(jobs, i, *keys):
    return y.prev.base.read(jobs, i, *keys, plan=p)


def validate(row, i):
    keys = {
        "axis",
        "matrices",
        "restored",
        "scores",
        "down",
        "reader",
        "native",
        "grid",
        "gram",
        "step",
    }
    if i >= 8:
        keys.update(("edits", "selected"))
        if i == 8:
            keys.add("geometry")
        check(set(row["edits"]) == EDIT_KEYS, "weight inventory")
    elif i % 2:
        keys.add("rank")
        y.numbers(row["rank"], (256,))
    check(
        set(row) == keys
        and all(row[k] == v for k, v in y.FROZEN.items())
        and tuple(row["scores"]) == p.ARMS
        and tuple(row["grid"]) == p.DIRECT
        and row["grid"]["held"]["scores"]["0"] == row["native"],
        "frame inventory",
    )
    for v in row["scores"].values():
        turns.base.r.screen.validate(v)
    gram = turns.validate_gram(row["gram"], (64,))
    step, error, actual = y.numbers(row["step"], (64, 3)).T
    size = np.sqrt(gram[:, 0, 0])
    check(
        np.array_equal(step[::2], -step[1::2])
        and (error >= 0).all()
        and (np.abs(actual - step) <= error + 1e-8).all()
        and (np.abs(size - abs(step)) <= error + 1e-8).all()
        and (abs(actual) <= size + 1e-8).all(),
        "movement",
    )
    for arm in row["grid"].values():
        check(
            set(arm["scores"]) == set(map(str, range(32)))
            and set(arm) == ({"scores"} if i < 8 else {"scores", "controls"}),
            "factor inventory",
        )
        if i >= 8:
            check(set(arm["controls"]) == set(p.PATHS), "path inventory")
            for rec in arm["controls"].values():
                check(set(rec) == {"plus", "minus", "gram"}, "rotations")
                turns.validate_gram(rec["gram"], (64,))


def geometry(stats, selected):
    check(
        len(set(selected)) == 8
        and min(selected) >= 0
        and max(selected) < 256
        and set(stats) == {"shared", "routed"},
        "selection",
    )
    h = y.numbers(stats["shared"], (1, 11))
    r = y.numbers(stats["routed"], (256, 11))
    a = np.isin(np.arange(256), selected)
    groups = {
        "shared": h,
        "routed": r,
        "eight": r[a],
        "others": r[~a],
        "all": np.vstack([h, r]),
    }
    out = {}
    for k, group in groups.items():
        check((group[:, 9] > 0).all() and (group[:, 10] >= 0).all(), "weight norms")
        gram = turns.validate_gram(group[:, :9].reshape(-1, 3, 3), (len(group),))
        ratio = float(np.sqrt(group[:, 10].sum() / group[:, 9].sum()))
        agg = turns.dose(gram.sum(0))
        length = float(abs(np.sqrt(gram[:, 0, 0].sum() / group[:, 9].sum()) - 1))
        out[k] = {
            **agg,
            "individual": turns.dose(gram),
            "remaining": ratio,
            "length": length,
            "valid": agg["matched"] and max(length, ratio) <= 0.05,
        }
    return out


def ranking(jobs):
    ranks = []
    for job in jobs:
        screen = [job[i]["rank"] for i in (1, 3, 5, 7)]
        ranks.append([sum(v) for v in zip(*screen, strict=True)])
    totals = [sum(v) for v in zip(*ranks, strict=True)]
    selected = p.select(totals)
    check(
        all(row["selected"] == selected for job in jobs for row in job[8:]),
        "frozen selection",
    )
    return selected, totals


def load(root=p.ROOT):
    jobs, meta = y.prev.base.prior.intake.load(root, p, "palm", 485, validate)
    check(meta["tokens"] == TOKENS, "tokenization")
    ref = root / "pivot-larch.json"
    digest = hashlib.sha256(ref.read_bytes()).hexdigest()
    check(digest == p.old.old.old.old.old.REFERENCE, "38 reference")
    weights = json.loads(ref.read_bytes())["weights"]
    selected, totals = ranking(jobs)
    hashes = {k: jobs[0][0][k] for k in ("reader", "down")}
    check(all(re.fullmatch("[a-f0-9]{64}", v) for v in hashes.values()), "matrix hash")
    params = geometry(jobs[0][8]["geometry"], selected)
    for j, job in enumerate(jobs):
        check(
            geometry(job[8]["geometry"], selected) == params, "same weight intervention"
        )
        replay = []
        for i, row in enumerate(job):
            check(
                row["restored"] == weights
                and all(row[k] == v for k, v in hashes.items()),
                "original source",
            )
            start = 96 * (i // 8)
            first = np.array(
                [
                    ord(w[0]) - 33
                    for pair in p.pairs()[start + j : start + 96 : 3]
                    for w in pair
                ]
            )
            y.prev.verify_endpoint(row["native"], row["scores"][p.NATIVE], first)
            scores = list(row.get("edits", {}).values())
            if i < 8:
                replay.append(
                    [row["grid"][k]["scores"][m] for k in p.DIRECT for m in ("0", "31")]
                )
            for arm in row["grid"].values():
                scores.extend(arm["scores"].values())
                scores.extend(
                    q[s]
                    for q in arm.get("controls", {}).values()
                    for s in ("plus", "minus")
                )
            y.prev.check_scores(scores, first)
        check(
            hashlib.sha256(
                json.dumps(replay, separators=(",", ":")).encode()
            ).hexdigest()
            == REPLAY[j],
            "all 481 endpoints",
        )
    meta["hashes"][ref.name] = digest
    return jobs, {
        **meta,
        **y.FROZEN,
        **hashes,
        "spec": p.spec(),
        "replay": REPLAY,
        "selected": selected,
        "ranking": totals,
        "parameters": params,
    }


def context(jobs, i):
    start = read(jobs, i, "native")
    first = [ord(x[0]) - 33 for x, _ in p.pairs()[i // 8 * 96 : i // 8 * 96 + 96]]
    answer = np.broadcast_to([32, 34] if i % 2 else np.array(first)[:, None], (96, 2))
    baseline = y.prev.eligibility({"lead": y.margin(start, answer)})
    raw = read(jobs, i, "step")
    lengths = np.linalg.norm(raw.reshape(32, 3, 2, 3), axis=0)
    error = np.divide(
        lengths[..., 1], lengths[..., 0], out=np.ones((3, 2)), where=lengths[..., 0] > 0
    )

    def rotation(*keys):
        return turns.turns(read(jobs, i, *keys, "gram"))["group"]

    paths = {
        k + "." + path: rotation("grid", k, "controls", path)
        for k in p.DIRECT
        for path in p.PATHS
    }
    coord = rotation()
    return answer, {
        "baseline": baseline,
        "error": float(error.max()),
        "input": coord,
        "paths": paths,
        "valid": bool(
            baseline["eligible"] and error.max() <= 0.05 and coord["matched"]
        ),
    }
