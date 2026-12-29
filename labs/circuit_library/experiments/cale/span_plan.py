"""New lists for separating closing brackets and spaces from the rest of layer 23."""

from experiments.cale import full, lab_plan, preflight
from experiments.cale import recombine_plan as prior
from experiments.cale.causal_stats import check

ROOT, WIDTH = prior.ROOT, prior.WIDTH
COHORTS = {"210": (280350, 280357), "211": (280358, 280361)}
SEEDS = {
    s: f"span-{g}{half}"
    for g, pair in COHORTS.items()
    for s, half in zip(pair, "ab", strict=True)
}
INPUTS = {
    280350: "423670409b04f3f11d4c417c115d076374236eb2b219e233a92d3d0a1e19102a",
    280357: "e46319b65b0b6c3baebe5876c50516ff06c9bc0eef5d9ca1cdec1d115e8ddff2",
    280358: "635548b7bd840df7188d1622b1e013c59b38fa35fd75c8f73c7d6563232f04e5",
    280361: "a319a40a53e844760e74ff2c32cbcd19e369984fab37dab6d6cc8abc3dd1ee55",
}
SIGNED = {
    280350: "ec3e6a1d422c5285c167fcee0b5b2ded1d1eca0d97b0b9363b6197f66a03344b",
    280357: "f3ba8df5b2c9788e3b9cc8631cef0d292be15e38e1c4a94417076093d4cedef3",
    280358: "f1e4555c699144ad396419e4df402eb1e10b5c0b6eefd5c29a7f172235f067fb",
    280361: "eee25706374ee21c027576f6e37d6b9fcdedb3c96aa356ed391f79258047330f",
}
L = [-40, -33]
B = [-39, -32]
S = [-38, -31]
J = sorted(B + S)
D = [-37, -36, -30, -29]
R = [i for i in range(-40, 0) if i not in L + J + D]
OTHER = [i + 14 for i in J]
SITES = {"L": L, "B": B, "S": S, "J": J, "D": D, "R": R, "other": OTHER}
CUTS = ("j", "r")
CUBE = ("l", "j", "r", "lj", "lr", "jr", "ljr", "d", "ld", "lb", "ls", "lo", "full")
PATHS = (
    "n0",
    "n1",
    "block",
    "keep",
    "near",
    "block0",
    "block1",
    "keep0",
    "keep1",
    "rescue",
    "revert",
)
ARMS = (*CUBE, *(a + "." + k for a in CUTS for k in PATHS))
KEYS = ["base"] + [a + x for a in ARMS for x in ("", ".fixed")]
RULES = {
    "model": preflight.REVISION,
    "prior": "Exclude all 8784 unordered earlier lists. Register two additional cohorts before inspecting any native outputs. 96 lists each, crossed prompts and original batches of eight as in 208. No reroll of errors.",
    "question": "Does the extra 23-output state that makes the first displayed option follow the new letter reside immediately after the two letters, or outside those letters, delimiters and digits?",
    "cohorts": {k: list(v) for k, v in COHORTS.items()},
    "native": prior.RULES["native"],
    "sites": SITES,
    "arms": list(ARMS),
    "design": "Swap AB vs BA only, mask XOR 1. Transfer from the natural same-question peer at output 23. L letters, B closing brackets, S spaces before digits, J=B+S, D four digits, R all other suffix positions including later options and answer prefix. Verify equal pre-option states. Measure all eight L,J,R combinations with D native. Add D, LD, LB, LS, L+four homologous later delimiter positions (lo), and full peer. Report four logits after recomputing layers 24-39, both final-expert backgrounds.",
    "primary": "First physical option, original AB, peer BA. Hypothesis LJ more effective than LR. Reverse is the rival. For either: B versus strongest non-B, and unique B signed win (+1, otherwise -1). Require positive after LX and increase over L, X, LD, lo, both LX direction controls and the rival LY in both measures. Require positive interaction (LX-L)-(X-base) for B minus A. Separately test residual joint dependence: LJR positive and stronger than LJ and LR in both measures, with positive (LJR-LR)-(LJ-L) on B minus A. No subset conditioning.",
    "specificity": "Measure subcomponents LB and LS in the L background. Predict LB greater than LS or reverse only if that direction passes for both measures. Report every physical slot and both AB/BA directions, ties fifth, same list counts, and nonqueried answers. Supporting first-slot effects never imply all slots.",
    "path": "For each X=J,R contrast LX against L. On output 24 block X back to L, keep X only on L, compare to two equal-norm signed direction controls for both edits, and a nearby L-position reset. Require positive B preference for keep, A for block, closer to LX for keep than L, block and both keep controls, closer to L for block than LX, near and both block controls. Distances are absolute B versus strongest margin gap and winner mismatch including tie. Exact 4-score rescue to LX and reversion to L. A path claim also requires LX beating L, X and both input rotations. R and J have different widths. Do not infer equal per-token strength or unique storage.",
    "invariants": "Verify all state replacements, lengths <=1e-9 relative error, exact paired full live scores, both rescues and reversions on both final backgrounds. Report directions separately. The final fixed background keeps the unedited receiver except at the last position. Baseline is always rechecked.",
    "inference": "All tests first slot AB, four rows per list including misses. Same PCG64 stratified list resampling 100000 draws and one-sided 0.025/1024 cutoff as 208 for all declared contrasts. Require positive lower and each of four 24-list panel means for each cohort and each final background individually. 210 is first test, 211 independent repeat. Never promote after a failed gate.",
}


def unique():
    q = prior.previous
    return len(q.f.history((*q.prior.SEEDS, *q.SEEDS, *prior.SEEDS, *SEEDS)))


def generate(seed):
    check(seed in SEEDS, "unregistered seed")
    return [
        r | {"id": r["id"].replace("recombine-", "span-", 1)}
        for r in prior.layout_rows(seed)
    ]


def batch_inputs(seed, tok):
    rows, ids, info = prior.encode_rows(generate(seed), tok)
    for t in ids:
        check(
            all(tok.decode([t[i]]) == ("]" if i in B else " ") for i in J),
            "delimiter token changed",
        )
    return rows, ids, info


def predictions(rows):
    gold = [r["prompt_gold"] for r in rows]
    return {
        "native": gold,
        "peer": [gold[i ^ 1] for i in range(len(rows))],
        "first_ab": [
            i for i, r in enumerate(rows) if r["slot"] == 0 and not r["mask"] & 1
        ],
    }


def contract(seed):
    rows = generate(seed)
    return {
        "seed": seed,
        "rules": RULES,
        "inputs": INPUTS[seed],
        "rows": lab_plan.digest(rows),
        "predictions": lab_plan.digest(predictions(rows)),
    }


def verify(folder):
    obj = preflight.read(folder / "rules.json")
    seed = obj["seed"]
    check(
        folder.name == SEEDS[seed]
        and obj == contract(seed)
        and lab_plan.digest(obj) == SIGNED[seed]
        and lab_plan.digest(preflight.read(folder / "predictions.json"))
        == obj["predictions"],
        "contract drift",
    )
    return seed


if __name__ == "__main__":
    check(unique() == 8976, "overlap")
    for seed, name in SEEDS.items():
        folder = ROOT / name
        obj = contract(seed)
        check(lab_plan.digest(obj) == SIGNED[seed], "unsigned plan")
        folder.mkdir(exist_ok=False)
        full.dump(folder / "rules.json", obj)
        full.dump(folder / "predictions.json", predictions(generate(seed)))
        verify(folder)
