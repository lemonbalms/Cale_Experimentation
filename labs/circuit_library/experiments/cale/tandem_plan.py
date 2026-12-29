"""Within-prompt tag by number experiment. Seal all levels before any scoring."""

from pathlib import Path

from experiments.cale import courier_plan as prev
from experiments.cale import full, lab_plan, preflight
from experiments.cale.causal_stats import check

ROOT = Path(__file__).parent
m, WIDTH, MASKS = prev.m, prev.WIDTH, prev.MASKS
COHORTS = {"199": (280294, 280297), "200": (280299, 280300)}
SEEDS = {
    seed: f"tandem-{tag}{suffix}"
    for tag, pair in COHORTS.items()
    for suffix, seed in zip("ab", pair, strict=True)
}
INPUTS = {
    280294: "d8efda7ff7ff2a18372156c6fb59495610439756693a84631114437ce2a17b18",
    280297: "9f1471e9e44e890f93568ceac41f235486f095bc02114e37531c6cd13fac4d15",
    280299: "c0265e5c1dd26437a895738f4d04f25e1a98b0ba97017dad5d8f83c2a2526f4b",
    280300: "4614119bafc559634addc061d45f083c751273ba6ca93e2a4b3235f9a6b3c530",
}
LAYERS = (19, 20, 21, 22, 23)
SITES = ("tag", "digits", "both")
ARMS = tuple(
    f"{donor}.{site}.{mode}"
    for donor in MASKS
    for site in (*SITES, "other")
    for mode in (("live",) if site == "other" else ("live", "n0", "n1", "lock"))
)
RULES = {
    "revision": preflight.REVISION,
    "cohorts": {k: list(v) for k, v in COHORTS.items()},
    "seeds": list(SEEDS),
    "mask": MASKS,
    "layers": list(LAYERS),
    "arms": list(ARMS),
    "baseline": prev.RULES["native"],
    "statistics": prev.RULES["statistics"],
    "interventions": "Move the two printed tags, the four candidate digit tokens, both sets, or the six analogous tokens of the unrelated options at the output of one layer. Two donors. Reinstate each component within the same pair. Verify both directions and restorations before propagation. Rerun the whole sequence and retain exact native A-D scores.",
    "control": "For each donor and layer permute the displacement on the same six token positions in both one-third directions within signed equal-magnitude groups, same permutations in all three arms. L2 relative error <=1e-9. Compare all contrasts with raw and with absolute control responses, including other for the two single interventions and label joint. Measure both the actual full forward and the same last expert input in the fixed native nonfinal batch at the final MoE. For sensitivity replay real transfers with preceding tokens locked at each subsequent layer. Compare same endpoint vs live rotations under matching final layout; never substitute a locked run for a failed primary test.",
    "forecast": "Number and tag can compensate at 19: slot donor single tag and single digits predict opposite but together predict original. At 23 predict loss of compensation, tag still switches, digits usually stays and joint switches. Rival assumes no compensation: slot joint always follows tag. Label donor tag and joint switch, digits and unrelated retain. Binary forecasts only at endpoints 19 and 23. Native final prompt target fixed; truth separate.",
    "test": "Use all 32 cells in each cohort. Let m be tracked minus rival score or choice, T=tag, D=digits, J=both, O=original. At each layer full slot recovery requires O-T,O-D,J-T,J-D,I=O+J-T-D, and I(slot)-I(label) >0, each over both absolute matched rotation contrasts, with singles over abs(O-other). The label check requires O-J positive and over both rotations and abs(O-other). Require raw positive, 4 positive panel means and positive stratified lower bound in every cell, both cohorts; no cell removal. Require live and fixed final expert input versions. Report locked-prefix sensitivity separately. Require both metrics to declare choice-specific recovery, >=90% of tracked retained in every slot cell for strong invariance. Report actual joint recovery among cases with both single flips, and full prompt separately.",
    "localization": "Predict decrease of slot interaction I from 19 to 23, also after subtracting label interaction, each over two absolute rotation differences. Test all adjacent pairs in the same direction with the same criteria. No breakpoint chosen by maximum observed effect. Require both metrics, both cohorts, live and fixed. Earlier observations 197/198 are exploratory. Directional change alone does not establish recovery or a binding weight.",
    "diagnostics": "Trace first post-edit layer for native and real tag/digits/both at pre-edit prefix. Compare incoming attention mixture, pre-expert residual, sorted routing choices, expert input, routed weights, expert output and layer output. Detect numerical drift without assuming a specific source. No score selection from diagnostics.",
    "decision": "Native gate as 197/198. Counterfactual endpoint prediction checks and same-row counts are descriptive. No fitted coordinates, gradients or weight claims. Single donor reversal is an algebraic control, not an independent experiment.",
}


def sites(r):
    q = prev.prior.sites(r, True)
    a = sorted(q["tag"] + q["digits"])
    b = sorted(
        -40 + j * 7 + pos
        for j, cand in enumerate(r["candidate"])
        if not cand
        for pos in (0, 3, 4)
    )
    check(len(set(a + b)) == 12 and set(b) <= set(q["other"]), "overlap")
    return {"tag": q["tag"], "digits": q["digits"], "both": a, "other": b}


def predictions(rows):
    meta = prev.forecasts(rows)
    pattern = {}
    for i in (19, 23):
        for d in MASKS:
            for k in (*SITES, "other"):
                main = (
                    k == "tag"
                    or (k == "digits" and d == "slot" and i == 19)
                    or (k == "both" and (d == "label" or i == 23))
                )
                pattern[f"{i}.{d}.{k}"] = {
                    "compensation": "rival" if main else "target",
                    "tag_dominates": "rival" if k == "both" or main else "target",
                }
    return {k: meta[k] for k in ("target", "rival", "gold")} | {"pattern": pattern}


def contract(seed):
    rows = m.p.generate(seed)
    return RULES | {
        "seed": seed,
        "rows": lab_plan.digest(rows),
        "tokens": INPUTS[seed],
        "sites": lab_plan.digest([sites(r) for r in rows]),
        "prompts": lab_plan.digest(m.prompts(rows, "tag")),
        "predictions": lab_plan.digest(predictions(rows)),
    }


def verify(folder):
    rules = preflight.read(folder / "rules.json")
    seed = rules["seed"]
    check(
        folder.name == SEEDS[seed]
        and rules == contract(seed)
        and lab_plan.digest(rules) == SIGNED[seed]
        and lab_plan.digest(preflight.read(folder / "predictions.json"))
        == rules["predictions"],
        "unsealed experiment",
    )
    return seed


def history():
    from experiments.cale import l38_plan as past
    from experiments.cale.region_audit import include

    seen = past.prior.history()
    for seed in past.FP:
        include(seen, past.generate(seed))
    for seed in (
        *m.SEEDS,
        *prev.prior.old.SEEDS,
        *prev.prior.SEEDS,
        *prev.SEEDS,
        *SEEDS,
    ):
        include(seen, m.p.generate(seed))
    check(len(seen) == 7968, "list count")
    return len(seen)


SIGNED = {
    280294: "bc770ee778d79862ca7183fcbda0697e7228a453431a522d7d62ce0905c6480a",
    280297: "fc7caea631b9ed697087f83eddb6713acd633f04c11b31100d3b3f5cce2d3980",
    280299: "e3013404184304a723df3bd85e55cb1437f6fa807263fdc8ee9923302085af8e",
    280300: "f60d8fbbfdecba85100e108ef2b0fa9201f189dbe1197cf48d4d961ebf5c3697",
}

if __name__ == "__main__":
    print("unique", history())
    for seed, name in SEEDS.items():
        folder = ROOT / name
        folder.mkdir(exist_ok=False)
        rules = contract(seed)
        print(seed, lab_plan.digest(rules))
        full.dump(folder / "rules.json", rules)
        full.dump(folder / "predictions.json", predictions(m.p.generate(seed)))
