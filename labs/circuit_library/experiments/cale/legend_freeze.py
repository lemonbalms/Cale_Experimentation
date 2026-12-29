"""Construct the native reference gate, input commitments and pre-score predictions."""

from experiments.cale import lab_plan, preflight
from experiments.cale import lagweight_plan as w
from experiments.cale import legend_plan as m
from experiments.cale.causal_stats import check

DONORS = m.MASKS
FLIP = ("label", "particle", "standard", "source")
HOLDS = ("slot", "value", "rank")
TERMS = ("r", "v", "both", "rv", "minus", "other", "prefix", "combined")
NORM = ("r", "v", "both", "rv", "minus")
FILTERS = tuple(w.GROUPS)
CONDITIONS = {
    "revision": preflight.REVISION,
    "study": "Frozen contrast from 183 and actual 186-189 lag-one weights on completely new noncanonical labels. Test both 48-list cohorts on all 1536 rows each. No filtering based on observed outcomes.",
    "masks": DONORS,
    "flip": list(FLIP),
    "hold": list(HOLDS),
    "primary": "XOR 2 swaps the printed labels only. XOR 6 moves the two labeled pairs, preserving output letters. Letter transfer predicts switch for 2 and retention for 6. A slot account predicts the reverse response to the same changes. Also test 4,1,8 (flip), 12,9 (keep). Behavioral target first for 에서 and last for 부터 regardless of truth (always last).",
    "native": m.p.RULES["native"]
    + " Use only the registered all-layout gate for interpreting label vs slot.",
    "basis": w.selection.BASIS,
    "map": w.MAP,
    "selectors": [128, 32],
    "arms": list(TERMS),
    "norm": list(NORM),
    "weights": list(FILTERS),
    "mechanism": "At L38 final incoming R and post-conv V -3 from assistant -4 change only 183 rank-3 projection each, separately and jointly. Also send full R,V and remove both projections. Use an equally long direction in the two unused letters at each site. Run two equal-size signed permutations at L38 pre-MLP X for each norm arm (minus from rv). No score patch. Run L39 with original prefix, donor prefix alone and combined with both. Separately zero the 128 selected filter coefficients (32 secondary), or equal absolute matched controls, at every position. Cross all/last/prefix for each filter. Restore activations and each filter, verify native BF16 scores in an independent plain process.",
    "tests": "For a label transfer require both cohorts native eligible. On label change require positive score and unique choice effects (base minus both and rv minus minus, also base minus rv) net of absolute matched control effects, both beats other and slot in both metrics. Minimal claim without a retention gate: differential causal sensitivity. For selective coding demand >=90% retention of tracked choice in each slot/value/rank cell for both and removal returning to receiver on label, plus positive controls standard, particle, source. Evaluate reversed slot preference with roles exchanged. Never conclude a unique representation from a difference alone.",
    "bounds": "48 independent lists in two panels of 24. Require positive means in both panels and positive paired bootstrap lower bound, 100000 PCG64 291953, tail .025/512, per ending x mask cell, all conjunctive. Choice = tracked +1, opposite -1, else 0 (ties fail). Score is tracked minus rival logit. Weight effects vs original less absolute paired change on each control. No generalization to new formats. Only follow L19/23 on independent transfer evidence.",
    "rotations": m.p.RULES["control_seeds"],
    "report": "All ties, truth, directional choices, contrary and retained cases. Freeze letter and slot predictions before native inference including individual choices, regardless of native success. Separately report final vs prefix crossings and physical deletions.",
}


def predictions(rows):
    a = [m.p.axes(r) for r in rows]
    target = [s["label"] for s in a]
    out = {"target": target, "gold": [r["gold"] for r in rows]}
    for name, bit in DONORS.items():
        printed = [a[i ^ bit]["label"] for i in range(len(rows))]
        positional = [
            m.p.LETTERS.index(r["letters"][a[i ^ bit]["slot"]])
            for i, r in enumerate(rows)
        ]
        check(
            all(
                (u != v) == (name in FLIP) for u, v in zip(target, printed, strict=True)
            ),
            "letter prediction",
        )
        check(
            all(
                (u != v) == (name in ("label", "slot"))
                for u, v in zip(printed, positional, strict=True)
            ),
            "slot prediction",
        )
        out[name] = {"letter": printed, "slot": positional}
    return out


def seal(root, form, evidence):
    return CONDITIONS | {
        "form": form,
        "discovery": evidence,
        "inputs": {
            str(seed): preflight.read(root / m.SEEDS[seed] / "token-hashes.json")[form]
            for seed in m.HELD
        },
        "predictions": {
            str(seed): lab_plan.digest(predictions(m.p.generate(seed)))
            for seed in m.HELD
        },
    }


def verify(root, seed):
    check(seed in m.HELD, "not held")
    path = root / m.SEEDS[seed]
    rules = preflight.read(path / "rules.json")
    check(rules == seal(root, rules["form"], rules["discovery"]), "different plan")
    check(
        preflight.read(path / "predictions.json") == predictions(m.p.generate(seed)),
        "forecasts",
    )
    check(
        lab_plan.digest(rules)
        == preflight.read(root / m.SEEDS[m.TRAIN] / "seal.json")["signature"],
        "unsigned",
    )
    return rules
