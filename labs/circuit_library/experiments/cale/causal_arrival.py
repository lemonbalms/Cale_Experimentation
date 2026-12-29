"""Follow exactly the L21 V transfer to the single position used for decoding."""

from itertools import pairwise

from experiments.cale import causal_tokmix as prior
from experiments.cale import lab_plan
from experiments.cale import paired_phrases as prompts
from experiments.cale.causal_stats import check

NAME = "arrival-127"
SEED = 280187
FRAMES = prior.FRAMES
BATCH = prior.BATCH
ROT = prior.ROT
FIRST = prior.FIRST
SITES = prior.SITES
DEPTHS = (23, 31, 38)
FORWARD = ("via", "all") + tuple("last" + str(i) for i in DEPTHS)
BACK = tuple("cut" + str(i) for i in DEPTHS)
EDITS = FORWARD + BACK
STEPS = {
    kind + str(t) + "_vs_" + str(s): (kind + str(t), kind + str(s))
    for s, t in pairwise(DEPTHS)
    for kind in ("last", "cut")
}
TESTS = EDITS + tuple(STEPS)
MULTIPLICITY = 4 * len(TESTS)


def arms(depth):
    keep = ["base", "noop", "replay", "rebuild"]
    for k in EDITS:
        if k in ("all", "via") or int(k[-2:]) <= depth:
            keep.extend([k, k + "_rot1", k + "_rot2"])
    keep.extend("open" + str(i) for i in DEPTHS if i <= depth)
    return tuple(keep)


ARMS = arms(39)
FINGERPRINTS = {
    280187: (
        "1078fdbd73d33466dcad8b340a59d2991a9a1c2143a85bad67aa11ca1a71e11b",
        "1359b56749408679e8457a39adb7a977c61dc48ce2b1f2201acaa5a40e65fc3f",
    ),
    280188: (
        "bfedb1e83d54d894f4a6103f4915958b3155a6dfe2469d075cc99b7eadcf85e4",
        "2c4adda1b70614f574f57ad1e5ac08d155d93a26d5a5847ce9949ade12fbea8b",
    ),
}
RULES = {
    "seed": SEED,
    "model": prior.RULES["model"],
    "frames": list(FRAMES),
    "batch": BATCH,
    "early": list(FIRST),
    "arms": list(ARMS),
    "depths": list(DEPTHS),
    "steps": {k: list(v) for k, v in STEPS.items()},
    "design": "Test only repeatedly verified V. Unfiltered 280187 and 280188. L19 joint exchange of list+choices, then transmit only option positions at L21 into otherwise intact baseline. L21 final token must equal its native value. At post-layer 23 (early), 31 or 38 independently replace only final prompt token with the V-run token on base (last), or replace the V-run final token with base (cut). The L39 final token is read by the decoder so do not test a tautological final swap. Keep V itself unchanged for all source states. Source and recipient always have identical inputs except for their interventions.",
    "control": "In each run check exact restoration, no-op, replay, L21 reset, reopening after each cut, unchanged causal prefix, equal and opposite magnitudes for last and cut and identical prefix of all last-only edits to their origin through L39. Two signed coordinate-permutation controls preserve token norm of the realized edit at each entry, from its actual start. Report readout token change and norm on the preceding 12 instruction and 24 option tokens separately.",
    "endpoints": prior.RULES["endpoints"],
    "comparison": "Forward effect last minus base. Cut effect via minus cut. For last and cut test late minus early on each adjacent sampled interval (31 over 23, 38 over 31) against the absolute difference of the corresponding two matched controls separately. Use paired list resamples. Do not infer timing from one significant endpoint alone.",
    "decision": "Require strict all and via first. For single position transmission or blocking require its own signed score and winner gates plus first/last swaps (or return to original after a strict V swap), rotation choices unchanged on both suffixes, both endings, one witness per panel of 24. For a mediated path require all, via, last and cut passing and intersection of strict V, last and cut witnesses in both panels, restored states and scores exact. Also report stricter intersection including whole L19 exchange. Require independent replication of each claim. Report step evidence only with strict all and via. Infer an increase over the sampled interval only when both directed effects increase for both endpoints. This tests state, not identity of writing weights.",
}


def rows():
    return prompts.make(SEED, FRAMES)


def contract_for(data, rules):
    text, ids = FINGERPRINTS[rules["seed"]]
    check(lab_plan.digest([prompts.render(r) for r in data]) == text, "prompt drift")
    return rules | {"rows": lab_plan.digest(data), "input_ids": ids, "sites": SITES}


def contract():
    return contract_for(rows(), RULES)
