"""Check all 40 counterfactual states, scores and route counts per screened error."""

import json

import numpy as np

from experiments.cale import lab_plan
from experiments.cale import pivot_company_report as prev
from experiments.cale import pivot_tally as p
from experiments.cale.causal_stats import check

ARMS = [s + "." + m for s in p.SIDES for m in p.MODES]
ALL = 2**40 - 1


def validate(item, meta, prior):
    check(item["meta"] == prior["meta"] == meta, "assignment")
    loads = np.asarray(item["counts"])
    check(
        loads.shape == (40, 2, 256)
        and loads.dtype.kind == "i"
        and (loads >= 0).all()
        and (loads <= 4032).all()
        and (loads.sum(-1) == 32256).all(),
        "peer counts",
    )
    probe = item["probe"]
    check(
        len(probe) == 3 and all(type(x) is int and 0 <= x <= 524288 for x in probe),
        "projection",
    )
    scores = item["scores"]
    masks = item["different"]
    check(set(scores) == set(masks) == set(ARMS), "arms")
    initial = prev.single(prior["scores"][0], meta["slot"])
    company = prior["scores"][2]
    check(
        scores["screen.native"] == initial and scores["company.native"] == company,
        "native replay",
    )
    for key in ARMS:
        record = scores[key]
        check(set(record) == set(initial), "score fields")
        prev.screen.raw.row("BCDE", {k: [v] * 8 for k, v in record.items()})
        flags = masks[key]
        check(
            len(flags) == 3 and all(type(x) is int and 0 <= x <= ALL for x in flags),
            "state mask",
        )
        side, mode = key.split(".")
        other = p.SIDES[1 - p.SIDES.index(side)] + "." + mode
        check(flags[2] == masks[other][2], "paired mask")
        for j, ref in enumerate(["screen.native", "company.native", other]):
            if mode == "native":
                check(masks[ref][p.SIDES.index(side)] == flags[j], "native symmetry")
            if not (flags[j] >> 39):
                check(
                    scores[key] == scores[ref],
                    "equal final states require equal scores",
                )
    for side in p.SIDES:
        check(masks[side + ".native"][p.SIDES.index(side)] == 0, "self mismatch")
        check(
            all(
                not ((a ^ b) & 1)
                for a, b in zip(
                    masks[side + ".first"], masks[side + ".swap"], strict=True
                )
            ),
            "first intervention",
        )
    return np.abs(loads[:, 0] - loads[:, 1]).sum(-1) // 2


def audit(item, meta, prior):
    distance = validate(item, meta, prior)
    masks = item["different"]
    scores = item["scores"]

    def compare(j, mode):
        key = p.SIDES[j] + "." + mode
        ref = j if mode == "restore" else 1 - j
        target = p.SIDES[ref] + (".grid" if mode == "grid" else ".native")
        diff = masks[key][2 if mode == "grid" else ref]
        return {
            "equal_layers": 40 - diff.bit_count(),
            "first_mismatch": (diff & -diff).bit_length() - 1 if diff else None,
            "score_equal": scores[key] == scores[target],
            "winner_equal": prev.outcome(scores[key])["winner"]
            == prev.outcome(scores[target])["winner"],
        }

    return {
        **meta,
        "different_gate_up_out": item["probe"],
        "rerouted_min": int(distance.min()),
        "rerouted_max": int(distance.max()),
        "outcome": {k: prev.outcome(scores[k]) for k in ARMS},
        "match": {
            s + "." + m: compare(j, m)
            for j, s in enumerate(p.SIDES)
            for m in p.MODES[1:]
        },
    }


def stats(cases):
    matches = {}
    for m in p.MODES[1:]:
        d = [x["match"][s + "." + m] for x in cases for s in p.SIDES]
        matches[m] = {
            "directional": len(d),
            "all_layers": sum(z["equal_layers"] == 40 for z in d),
            "scores": sum(z["score_equal"] for z in d),
            "winner": sum(z["winner_equal"] for z in d),
            "both": sum(z["score_equal"] and z["equal_layers"] == 40 for z in d),
        }
    return {
        "n": len(cases),
        "first_different": [
            sum(x["different_gate_up_out"][k] > 0 for x in cases) for k in range(3)
        ],
        "rerouted_range": [
            min(x["rerouted_min"] for x in cases),
            max(x["rerouted_max"] for x in cases),
        ],
        "match": matches,
        "correct": {k: sum(x["outcome"][k]["lead"] > 0 for x in cases) for k in ARMS},
        "ties": {
            k: sum(x["outcome"][k]["winner"] is None for x in cases) for k in ARMS
        },
    }


def main(root=p.ROOT):
    summary = p.prior.prior.references(root)
    check(summary == prev.screen.main(root), "screen")
    cases = []
    hashes = {}
    for job in range(3):
        read = prev.screen.raw.read
        original = read(root / f"pivot-372/company-{job}.json", hashes)
        x = read(root / f"pivot-374/tally-{job}.json", hashes)
        check(
            x["job"] == original["job"] == job
            and x["plan"] == lab_plan.digest(p.PLAN)
            and original["plan"] == lab_plan.digest(p.prior.PLAN)
            and x["summary"] == original["summary"] == lab_plan.digest(summary),
            "protocol",
        )
        for item, (meta, _), ref in zip(
            x["items"], p.trials(summary, job), original["items"], strict=True
        ):
            cases.append(audit(item, meta, ref))
    cases.sort(key=lambda r: (r["cohort"], r["case"]))
    return {
        "plan": lab_plan.digest(p.PLAN),
        "hashes": hashes,
        "total": stats(cases),
        "cohorts": {k: stats([r for r in cases if r["cohort"] == k]) for k in "AB"},
        "cases": cases,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
