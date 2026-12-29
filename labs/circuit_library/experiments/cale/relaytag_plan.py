"""Does the label already travel through the fixed instruction at L19 or L23?"""

from pathlib import Path

from experiments.cale import full, lab_plan, preflight
from experiments.cale import legend_freeze as z
from experiments.cale import legend_plan as m
from experiments.cale.causal_stats import check

ROOT = Path(__file__).parent
SEEDS = {280280: "relaytag-193", 280281: "relaytag-194"}
INPUTS = {
    280280: "cb29d5179bd9da126afa787f53bd51b331e028abdb0fbcc5f45f24acbbab4253",
    280281: "6143c25477ce6011810989eac0047d63b7bf7ea68d37ebed615af722570a9e4f",
}
MASKS = {"label": 2, "slot": 6}
LAYERS = (19, 23)
WIDTH = 13
ARMS = tuple(f"{d}_{i}_{k}" for d in MASKS for i in LAYERS for k in ("prefix", "tail"))
RULES = {
    "revision": preflight.REVISION,
    "input": "Two new 48-list cohorts, all 32 variants each. Tag spelling as locked in 190. Keep all rows and ties. Same gate as 191-192. No filtering.",
    "native": z.CONDITIONS["native"],
    "form": "tag",
    "layers": list(LAYERS),
    "masks": MASKS,
    "arms": list(ARMS),
    "prediction": "Early choice is still read from the changing prefix, so moving the prefix at either boundary should transfer the new letter more often than moving the fixed instruction. Physical slot change without printed letter change should preserve. If the opposite wins report it separately. No extrapolation to other prompts.",
    "cut": "At the output of each layer, transplant only the fixed final 13 instruction and chat tokens, or the complete complementary prefix containing every variable input. Same permutation in both directions within original eight. Check prefix(i) equals tail(i xor mask) in tensor space before reuse. Restore each swap at the split. Run all layers after that, with no prompt-dependent extra input. Full changed input is the unmodified donor. Independently replay unchanged input.",
    "route": "At L38 use each intervened state to supply R and the -4 attention input producing V at -3. Apply the same two fixed 3-direction 183 projections in native background, full R+V and removal of projections from full. Recompute last L38 expert and L39. Each of the three X changes checked against two norm-exact rotations at the same starting X. Require bitwise native and activation restoration. Direct changes at the early split have complementary swaps as controls, not matched rotations there.",
    "basis": z.CONDITIONS["basis"],
    "controls": z.CONDITIONS["rotations"],
    "decision": "Native eligibility and both signs mandatory. Require positive lower bound and panel means for label direct and for projected transfer, full and removal net of each absolute rotation. Require direct and projected label over matched slot, and over complementary segment. Both score and choice, both studies and every cell. Report separate results by boundary. Specificity requires max 10% failure to preserve original tracked response in each slot and labeled restore cell (removing projected directions). Never infer the operator that selected a number solely from these crossovers.",
    "statistics": z.CONDITIONS["bounds"],
    "geometry": "Predict ordered label pairs from change in R alone, V alone and sum of cosines against 12 ordered differences of 183 class centers with no test question, label pair or answer supplied. For label expected direction check >=75% per cell; report native and post-patch pair matches separately. Compare raw and projected behavior.",
}


def contract(seed):
    rows = m.p.generate(seed)
    return RULES | {
        "seed": seed,
        "rows": lab_plan.digest(rows),
        "tokens": INPUTS[seed],
        "prompts": lab_plan.digest(m.prompts(rows, "tag")),
        "predictions": lab_plan.digest(z.predictions(rows)),
    }


def verify(folder):
    rules = preflight.read(folder / "rules.json")
    seed = rules["seed"]
    check(
        folder.name == SEEDS[seed]
        and rules == contract(seed)
        and lab_plan.digest(rules) == SIGNED[seed],
        "changed plan",
    )
    pred = preflight.read(folder / "predictions.json")
    check(rules["predictions"] == lab_plan.digest(pred), "changed prediction")
    return seed


def history():
    from experiments.cale import l38_plan as past
    from experiments.cale.region_audit import include

    seen = past.prior.history()
    for seed in past.FP:
        include(seen, past.generate(seed))
    for seed in (*m.SEEDS, *SEEDS):
        include(seen, m.p.generate(seed))
    check(len(seen) == 7392, "duplicate list")
    return len(seen)


SIGNED = {
    280280: "a5de50b3f2cf5b05d79351b3b45d990ce8fa8d70f7021a727af0a5bb69ac720b",
    280281: "39b212be04908febaf5e85e6c065c100730940c2a8c7b4248817b64a36b0a1ab",
}
if __name__ == "__main__":
    print("unique", history())
    for seed, name in SEEDS.items():
        folder = ROOT / name
        folder.mkdir(exist_ok=False)
        rules = contract(seed)
        print(seed, lab_plan.digest(rules))
        full.dump(folder / "rules.json", rules)
        full.dump(folder / "predictions.json", z.predictions(m.p.generate(seed)))
