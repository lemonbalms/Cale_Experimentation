"""Learn two rank-three letter spaces on discovery lists, then test out of sample."""

TRAIN = 280266
SEEDS = {TRAIN: "contrast-183", 280267: "contrast-184", 280268: "contrast-185"}
TEST = tuple(SEEDS)[1:]
# The pre-MLP X change of each L38 intervention is the object of its controls.
EARLY = (
    "r",
    "v",
    "both",
    "other",
    "nuisance",
    "rv",
    "pair",
    "minus",
    "cut",
    "without_r",
    "without_v",
)
LATE = {
    "context": "base",
    "both_context": "both",
    "rv_context": "rv",
    "pair_context": "pair",
}
TERMS = (*EARLY, *LATE)
CUTS = ("minus", "cut", "without_r", "without_v")
ANCHORS = {
    "minus": "rv",
    "cut": "pair",
    "without_r": "rv",
    "without_v": "rv",
    **{k: v for k, v in LATE.items() if v != "base"},
}
PAIRS = {
    a + "_over_" + b: [a, b]
    for a, b in [
        ("both", "other"),
        ("both", "nuisance"),
        ("both", "r"),
        ("both", "v"),
        ("rv", "both"),
        ("pair", "rv"),
    ]
}
RESTORE = {
    "back": "base",
    "reopen": "rv",
    "reassemble": "pair",
    "redo": "both",
    **{"reset_" + key: v for key, v in LATE.items()},
}
RULES = {
    "exploration": TRAIN,
    "confirm": list(TEST),
    "site": "Only L38 final receiver R and post-convolution V at -3 produced by replacing assistant (-4) in its native surroundings. No K/Q/other V, gate or gain substitution except pair and cut which use all effects of changing assistant. Preserve receiver prefix. Recompute native 38 MLP, L39, readout. Context arms also exchange pre-last K and V at L39, verify live replay, compare to same-length controls at L39 X. Exact resets required.",
    "basis": "Use discovery inputs only, all 384 prompts. For each site take the difference to the opposite tracked letter by particle swap and display swap; average both, group by receiver tracked letter, subtract mean and span with the first three of four centered class means. Test on disjoint lists without label routing. Nuisance uses signed particle and display contrasts averaged regardless of letter, orthogonalized to those three dimensions. Other uses difference between two unused letter centroids in alphabetical order with length of projected update per site. Other alone uses static option layout at test. Record actual BF16 length ratios.",
    "terms": "r,v,both transfer rank-3 components; rv transfers full R and -3 V, pair full R and assistant. minus and cut subtract projected components from rv and pair respectively. without_r and without_v remove each projected component separately from rv. Measure changes after actual BF16 rounding. Two norm-exact X rotation controls relative to each arm's anchor. Controls do not estimate dose at other sites.",
    "predict": "Fit discovery only. Ridge regression on native and specified interventions, predict all four centered logits from 3 R coordinates, 3 V coordinates after patch and 6 native coordinates of context source. Compare with six-coordinate model ignoring context. No target scores, gold, prompt ids or arm indicators as features. Standardize using discovery only, ridge 0.001 times sample count, unpenalized intercept. Predictions written and hashed before either held-out native or edited scores. Report ties as failures. Compare to fixed expected source and opposite-letter rules. Predict arm-specific choice, flips and stays against natural native actual winners; separately evaluate effect of changing context from corresponding pre-context prediction.",
    "decision": "Only 184+185 count towards independent claims. Both cohorts must pass native eligibility. Require both single donors and both signs, score and unique choice with norm controls and same-donor retention per common test for both and minus for a shared functional component; require cut as well for whole assistant. Specificity requires both_over_other and both_over_nuisance. Report score and choice separately even on failure. A passing prediction requires >=90% exact unique letter for each donor and each confirmation cohort, >=90% precision and recall of changes and stays pooled separately per cohort, for both projected and both_context separately. To claim context gain also require positive lower bound vs reduced readout in paired list bootstrap in each confirmation, and >=90% precision and recall on induced context changes. No mechanistic claim from accuracy alone.",
}
SIGNED = {
    280266: "d67a7f73d75ccc4d00d6cb9d388fd9938e09ec67a7450fc5f15b115aaa18a400",
    280267: "105eda653c47fbdea3da29e42afcca96c1bc471f7605578cbf776336f8ac67aa",
    280268: "1db0baf50b2d316f638b8868a4b45c7e4ffdf71537c8c284e5a842d64fc3c96a",
}
