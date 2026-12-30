"""Bind exact column exchanges to ranked and held-out source rows."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_ruler_report as ruler
from experiments.cale import pivot_teak as p
from experiments.cale import pivot_yew_data as prior
from experiments.cale.causal_stats import check

TOKENS = [
    "693645a982b74d2ea277c76f48809a6cbd495e932bcb2a2fb4cabec9f970cf0a",
    "8e00a70901de344f4db3191eb94b8862d52b1d0e7005bdde8353e6a210b195d9",
    "560e4b0140210eae6f90e6be51d2fb2c2501a6afe3391530de7c00ec347bbf45",
]
ORIGINAL = {
    "reader": "44e7395e1a087e1ac9ffe941f22e4a117d174b50bbc042b1506f92b65e21f465",
    "down": "cf471965a725ecb487119080a1e9c904485d73b711e9b5331c27dd0c0666b013",
    "screen": [
        "03b43674db41b8c98b2b58159cef6c0a5675e5ccd1bbf8afc650d03591eb7292",
        "0cdf21398d39cb89678982a8eeeb43628f31193245b4aeac2b84effd59e0b5c9",
        "51f348568e69b9e91fed4f5be2b7832a8f51a46491377f1f53e55a4d02947e3f",
    ],
}
SCORES = {"start", "end"} | {
    f"{k}.{name}" for k in p.SETS for name in ("only", "except", "act", "up")
}
CONTROLS = {"full"} | {f"{k}.{name}" for k in p.SETS for name in p.EDGES}
EDITS = {f"{k}.{kind}" for k in p.SETS for kind in p.EDITS}
VARIANTS = {f"{k}.{s}" for k in EDITS for s in ("edit", *p.NULLS)}
turns = prior.rotate
numbers = prior.numbers


def inventory(panel):
    check(
        set(panel) == {"scores", "controls", "weights"}
        and set(panel["scores"]) == SCORES
        and set(panel["controls"]) == CONTROLS
        and set(panel["weights"]) == VARIANTS,
        "full intervention inventory",
    )
    rows = list(panel["scores"].values())
    for control in panel["controls"].values():
        check(set(control) == {"gram", *p.NULLS}, "controls")
        turns.validate_gram(control["gram"], (64,))
        rows.extend(control[s] for s in p.NULLS)
    for w in panel["weights"].values():
        check(set(w) == {"start", "end"}, "paired endpoints")
        rows.extend(w.values())
    return rows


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
        keys.update(("selected", "contexts"))
        if i == 8:
            keys.add("geometry")
        check(
            tuple(row["contexts"]) == p.contexts(i)
            and row["contexts"]["native"]["scores"]["end"] == row["native"],
            "exact native",
        )
        if "axis" in p.contexts(i):
            keys.update(("step", "gram"))
            gram = turns.validate_gram(row["gram"], (64,))
            step, error, actual = numbers(row["step"], (64, 3)).T
            length = gram[:, 0, 0] ** 0.5
            check(
                np.array_equal(step[::2], -step[1::2])
                and (error >= 0).all()
                and (abs(actual - step) <= error + 1e-8).all()
                and (abs(length - abs(step)) <= error + 1e-8).all()
                and (abs(actual) <= length + 1e-8).all(),
                "projected endpoints",
            )
    check(
        set(row) == keys
        and all(row[k] == v for k, v in prior.FROZEN.items())
        and all(row[k] == ORIGINAL[k] for k in ("reader", "down"))
        and tuple(row["scores"]) == p.ARMS,
        "frame fields",
    )
    for score in row["scores"].values():
        turns.base.r.screen.validate(score)


def parameters(stats, selected, norms):
    check(set(stats) == EDITS, "parameter inventory")
    out = {}
    for k, rec in stats.items():
        group, kind = k.split(".")
        check(set(rec) == {"gram", "ideal", "original", "remaining"}, "geometry fields")
        gram = turns.validate_gram(rec["gram"], ())
        ideal, original, remaining = numbers(
            [rec[x] for x in ("ideal", "original", "remaining")], (3,)
        )
        length = np.linalg.norm(np.array(norms)[selected[group]])
        check(
            length > 0
            and 0 < original <= length + 1e-10
            and remaining >= 0
            and abs(ideal - (length if kind == "cut" else original)) < 1e-8,
            "parameter norm",
        )
        if kind == "cut":
            check(remaining == 0, "weight cut")
        err = float(abs(gram[0, 0] ** 0.5 / ideal - 1))
        ratio = float(remaining / original)
        matches = turns.dose(gram)
        out[k] = {
            **matches,
            "error": err,
            "ratio": ratio,
            "norm": float(length),
            "valid": matches["matched"] and max(err, ratio) <= 0.05,
        }
    return out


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
    jobs, hashes, fold = ruler.load(
        root, p, "teak", 489, "lattice", validate, source_id=406, groups=len(p.PANELS)
    )
    selected, totals, norms = rank(jobs)
    params = parameters(jobs[0][8]["geometry"], selected, norms)
    ref = root / "pivot-larch.json"
    hashes[ref.name] = hashlib.sha256(ref.read_bytes()).hexdigest()
    check(hashes[ref.name] == p.old.old.old.old.old.old.REFERENCE, "38 reference")
    weights = json.loads(ref.read_bytes())["weights"]
    for j, job in enumerate(jobs):
        check(
            parameters(job[8]["geometry"], selected, norms) == params,
            "replicated parameter geometry",
        )
        source = root / f"pivot-489/teak-{j}.json"
        check(json.loads(source.read_bytes())["tokens"] == TOKENS[j], "tokens")
        screen = json.dumps(
            [r["native"] for r in job[:8]], separators=(",", ":")
        ).encode()
        check(
            hashlib.sha256(screen).hexdigest() == ORIGINAL["screen"][j], "screen replay"
        )
        for i, row in enumerate(job):
            check(row["restored"] == weights, "restored 38")
            start = 96 * (i // 8)
            first = np.array(
                [
                    ord(w[0]) - 33
                    for pair in p.pairs()[start + j : start + 96 : 3]
                    for w in pair
                ]
            )
            prior.prev.verify_endpoint(row["native"], row["scores"][p.NATIVE], first)
            rows = [row["native"]]
            for panel in row.get("contexts", {}).values():
                rows.extend(inventory(panel))
            prior.prev.check_scores(rows, first)
    return jobs, {
        "hashes": hashes,
        "fold": fold,
        "tokens": TOKENS,
        "spec": p.spec(),
        "selected": selected,
        "ranks": totals,
        "norms": norms,
        "parameters": params,
        **prior.FROZEN,
        **ORIGINAL,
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


def endpoints(rows, i):
    start = i // 8 * 96
    first = [ord(a[0]) - 33 for a, _ in rows[start : start + 96]]
    endings = [ord(x) - 33 for x in p.PANELS[i // 8][:2]]
    return np.broadcast_to(endings if i % 2 else np.array(first)[:, None], (96, 2))


def margin(raw, answer):
    target = np.where(
        answer < 36,
        np.take_along_axis(
            raw[..., :4], np.clip(answer - 32, 0, 3)[..., None], axis=-1
        )[..., 0],
        raw[..., 4],
    )
    return target - np.where(raw[..., 5] == answer, raw[..., 8], raw[..., 7])


def geometry(jobs, i, ctx):
    clean = read(jobs, i, "native")
    truth = endpoints(p.pairs(), i)
    base = prior.prev.eligibility({"lead": margin(clean, truth)})
    report = {"baseline": base, "valid": base["eligible"], "error": 0.0}
    if ctx == "axis":
        step = read(jobs, i, "step")
        norms = np.linalg.norm(step.reshape(32, 3, 2, 3), axis=0)
        error = np.divide(
            norms[..., 1], norms[..., 0], out=np.ones((3, 2)), where=norms[..., 0] > 0
        )
        report["input"] = turns.turns(read(jobs, i, "gram"))["group"]
        report["error"] = float(error.max())
        report["valid"] = bool(
            base["eligible"] and report["input"]["matched"] and report["error"] <= 0.05
        )
    report["controls"] = {
        k: turns.turns(read(jobs, i, "contexts", ctx, "controls", k, "gram"))["group"]
        for k in sorted(CONTROLS)
    }
    return truth, report
