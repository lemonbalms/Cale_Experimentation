"""Split two tag states at 23, then cross tags and their complement at 24."""

from experiments.cale import flank_inputs as f
from experiments.cale import flank_repeat as pilot
from experiments.cale import full, lab_plan, preflight
from experiments.cale.causal_stats import check

COHORTS = {"204": (280313, 280314), "205": (280318, 280319)}
SEEDS = {
    s: f"carry-{g}{a}"
    for g, pair in COHORTS.items()
    for s, a in zip(pair, "ab", strict=True)
}
ROOT, WIDTH = f.ROOT, 13
INPUTS = {
    280313: "8503ca61a260811b0008991f9a41f47c8f6278e34a7b67ac48db98db56a9cd35",
    280314: "7b02ba4ce41c7c16de437ac45dae82ed0124dd2bdb78ba875f7de5d51c0a9adc",
    280318: "8908bf4f8ea552ab92b5f796207a602271db1a8f14d71fbbfa4d00a450579659",
    280319: "efa35e61c42cf0ad4843dd99a41fc475c1a163e8501b650a05f8362f5a3de54e",
}
SIGNED = {
    280313: "46681343ec92684e38cff4e35ad1c22cff7c1d78fabc98f419d5e9eb550bdaf7",
    280314: "8d2ef338816bf1ce1c6a7061640e58275504bd2773e37c9510d9c3365ab97df4",
    280318: "9da7ddc87a20004b15936861226c2a4850aadd6162b6786f9670b8a4efc797fb",
    280319: "13e55651591568dd3e4fff8da53835e3d94e940d8c6a98f646ba687c12c064c7",
}
MODES = {"aligned": 0, "moved": 3}
BACKGROUNDS = ("live", "lock")
SITES = ("first", "second", "both")
TESTS = (*SITES, "block", "keep")
ARMS = (
    "A",
    "other",
    *(n + end for n in TESTS for end in ("", ".n0", ".n1")),
    "near",
    "rescue",
    "revert",
)
# g=0 has identical context at the splice and serves only as a negative control.
NEGATIVE = ("A", "both")
RULES = {
    "purpose": "Determine which printed letter can transmit a change in earlier context and whether it is transmitted through those positions after layer 24. Layer indices start at zero.",
    "model": preflight.REVISION,
    "cohorts": {k: list(v) for k, v in COHORTS.items()},
    "native": pilot.RULES["confirmation"],
    "baseline": "First vs last number in Korean (edge). Same 32 conditions per list and six pair gates as flank; the tracked endpoint is the correct one. No fitted selection. Compare all 16 receiver masks for g=1 after native gate in both 96-list cohorts. Test the opposite order g=0 as an exact future-letter control with two separate endpoint forwards. If state or logit equality fails, report it and withhold causal attribution.",
    "pairs": f.PAIRS,
    "contexts": MODES,
    "splice": "Let X be the true receiver. A copies only candidate tags of X XOR mode into X at layer 23. B copies the candidate tags of X XOR mode XOR4. Thus each pair differs only through exposure to two earlier unrelated letters. Aligned A is native. In moved, A and B read the opposite placement of two intact candidate (tag,number) pairs. Intervene on first, second, both. At 23 other replaces two actual unrelated tags of A from X XOR4. No raw text is changed downstream.",
    "path": "After 24, block starts from B and restores only both tag states to A, keep starts from A and restores only those states to B. Near restores from B to A at the two first digit positions. Rescue reinstates B tags into block and replays independently. Revert restores A tags in keep and replays independently. Require exact state and all four logit recovery. This verifies reversibility; the measured attenuation is the evidence for mediation.",
    "controls": "For each of first,second,both at 23 and block,keep at 24, use two signed permutations within each receiving token's absolute-magnitude groups. Match that specific displacement (A to B, B to A for block) to 1e-9 relative L2 per token. Record displacement norms and cosines. Recompute all layers on unchanged batches of 8; lock repeats with the positions before the earlier candidate tag reset to A after layers 24..38. Other uses the true start of its earlier edit. At final MoE compare actual computation and with all nonfinal expert inputs set to native. Always require exact unmodified baseline.",
    "statistics": "Predeclare paired means over 16 related masks per list. Preserve all individual cells and panel means. PCG64 291953, 100000 stratified list draws from four 24-list panels. Require every panel positive and lower .025/512 above zero, independently both cohorts and both live and fixed final MoE layouts. Lock and lock_fixed repeat separately. Retain failures. A positive mean need not hold in every cell. No tests restricted to originally correct or successful examples.",
    "metrics": "Compare each variant V to A by absolute change in target-minus-rival logit and strict switch between the two unique winners (ties and other choices never switch). Keep truth, ties and all choices. For influence at 23 require both measures above each equal-length control and other. Predict first has greater effects than second since it directly follows distractors; compare both signs and both sites vs controls. Compare joint susceptibility moved minus aligned. Predict moved amplification; aligned target recognition may protect choices. No transfer from moved to aligned if either metric fails.",
    "path_tests": "Predict block reduces B-vs-A effect beyond both equal-length block variants and near. Require E(B)-E(block)>0, E(control)-E(block)>0 for n0,n1,near. Predict E(keep)>0 and above both equal-length keep controls. Predict E(keep)>E(block). Require 23 joint, block and keep over controls plus rescue and revert for supported passage through tags at 24. Test for spill by E(block)>0 and for unique sufficiency by exact keep=B and block=A. Sensitivity checks cannot upgrade failed primary results.",
    "diagnostic": "For the four cells of the 24 cut compare every actual output, strict A-B switches restored by block or reproduced by keep, and the number of positions outside the tags affected. Counts do not certify complete transmission. No attribution to a weight or attention component.",
    "arms": list(ARMS),
    "negative": list(NEGATIVE),
    "backgrounds": list(BACKGROUNDS),
}


def generate(seed):
    return pilot.generate(seed, "edge")


def batch_inputs(seed, tok):
    return pilot.encode(seed, "edge", tok)


def positions(row):
    q = f.prior.sites(row)
    return {"tag": q["tag"], "near": q["digits"][::2], "other": q["other"][::3]}


def contract(seed):
    rows = generate(seed)
    return {
        "seed": seed,
        "rules": RULES,
        "inputs": INPUTS[seed],
        "rows": lab_plan.digest(rows),
        "positions": lab_plan.digest([positions(r) for r in rows]),
        "targets": lab_plan.digest(pilot.targets(rows)),
    }


def verify(folder):
    obj = preflight.read(folder / "rules.json")
    seed = obj["seed"]
    check(
        folder.name == SEEDS[seed]
        and obj == contract(seed)
        and lab_plan.digest(obj) == SIGNED[seed],
        "changed experiment",
    )
    return seed


def unique():
    return len(f.history(SEEDS))


if __name__ == "__main__":
    print("unique", unique())
    for seed, name in SEEDS.items():
        folder = ROOT / name
        folder.mkdir(exist_ok=False)
        obj = contract(seed)
        full.dump(folder / "rules.json", obj)
        print(seed, lab_plan.digest(obj))
