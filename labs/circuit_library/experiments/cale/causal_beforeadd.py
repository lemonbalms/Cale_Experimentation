"""Cross the incoming and added states for a natural pair at L19."""

from experiments.cale import causal_phrases as old
from experiments.cale import lab_plan
from experiments.cale.causal_stats import check

NAME = "beforeadd-115"
SEED = 280175
FRAMES = (0, 4)
EDITS = ("all", "pre", "write", "f")
ARMS = tuple(k.replace("g_rot", "pre_rot") if k != "g" else "pre" for k in old.ARMS)
BATCH = old.BATCH
SITES = "cceb48d80d7d52710f9f1489c1fc5ecd38bc903a1ce7e5a2b5b9b232ee3b1f3b"
FINGERPRINTS = {
    280175: (
        "ba97fe1eefd95a126158f2e0d5a111cc7c9953994b4391a561bb5db33b2f31d9",
        "7d26945ffe9cb07ffb6d333a55d76ad275ebc772b46f0810944d0f26ecaf9c06",
    ),
    280176: (
        "ee9cebb34869a11a30026de396d99ce9a20833d5df7a0909ec470f0ff182c082",
        "2e6e28e2ba019abab9116a63404533122641fc848587a9f5831524ec5317734d",
    ),
}
PARENT = "756d665f92387b71556791fb130b26ab36dfdea87dbf70a62c5f0b7a5d728265"
RULES = {
    "seed": SEED,
    "model": old.RULES["model"],
    "parent": PARENT,
    "frames": list(FRAMES),
    "batch": BATCH,
    "arms": list(ARMS),
    "design": "Original anchor plus frame chosen solely by the discovery native rule. Separate evaluations. No substitutions, no logit filtering. At L19, on 43 matched list/option sites of each natural pair, exchange whole post-add state (all), just incoming state while holding local expert addition fixed (pre), just the addition (write), or expert content with local stream gains (f). Keep other tokens in receiver. Each gets two signed within-token norm-matched rotations of its realized update. Restore by double swap and independently recompute original. Holdout lists, 2 endings, 2 particles. Same forced-choice readout. No head ablation.",
    "primary": "For each frame, final physical last minus first gap, and signed winner (+1 last,-1 first,0 other/tie), require positive native mean (부터 minus 에서). On each particle separately test movement toward the opposite run: edited minus base on 에서, base minus edited on 부터. Each must exceed zero and absolute paired effects of each of the two rotations. Require positive means within both panels, and positive corrected lower bounds, on both endings and both fresh experiments. For additional contrasts test pre minus write, all minus write (incoming effect with transplanted addition), all minus pre (addition effect with transplanted input), against corresponding absolute paired differences of rotations. No unique storage claim.",
    "analysis": "28 conjunction hypotheses (two frames, two endpoints, seven interventions or differences). Conservative 30-test correction with 100000 paired stratified draws on 24+24 lists, seed 291953, lower quantile 0.025/30, round to ten decimal places. A strict behavioral transfer also needs both scores and winners to pass, and at least one same-list strict bidirectional first/last exchange per panel on both endings with all rotation outcomes unchanged on both cohorts. If the two native choices do not contrast enough, report the opportunity counts. For the discovery-selected phrasing also recheck eligibility and report it independently. Do not replace the selected phrasing if eligibility fails.",
    "next": "Only a successful incoming-state transfer advances to tracing its downstream necessity on the answer, keeping the original and selected phrasings separate.",
}


def rows():
    return old.prompts.make(SEED, FRAMES)


def contract_for(data, rules):
    seed = rules["seed"]
    check(
        lab_plan.digest([old.prompts.render(r) for r in data]) == FINGERPRINTS[seed][0],
        "prompt drift",
    )
    return rules | {
        "rows": lab_plan.digest(data),
        "input_ids": FINGERPRINTS[seed][1],
        "sites": SITES,
    }


def contract():
    return contract_for(rows(), RULES)
