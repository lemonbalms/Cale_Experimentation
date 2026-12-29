"""Cross actual skip/attention displacement lengths at the L39 MLP input."""

from experiments.cale import causal_bypass as prior
from experiments.cale import lab_plan
from experiments.cale import paired_phrases as prompts
from experiments.cale.causal_stats import check

NAME = "normswap-133"
SEED = 280197
FRAMES = prior.FRAMES
BATCH = prior.BATCH
FIRST = prior.FIRST
MIDDLE = prior.MIDDLE
SITES = prior.SITES
ROT = prior.ROT
FORWARD = prior.FORWARD + ("s_at_a", "a_at_s")
BACK = prior.BACK + ("rs_at_a", "ra_at_s")
EXTRA = ("s_at_a", "a_at_s", "rs_at_a", "ra_at_s")
EDITS = prior.EDITS + EXTRA
PAIRS = {
    prefix + scale + "_" + choice: (prefix + first, prefix + second)
    for prefix in ("", "r")
    for scale, skip, attn in (("s", "skip", "a_at_s"), ("a", "s_at_a", "attn"))
    for choice, first, second in (("skip", skip, attn), ("attn", attn, skip))
}
TESTS = prior.TESTS + EXTRA + tuple(PAIRS)
MULTIPLICITY = 4 * len(TESTS)
ORIGIN = {
    k + s: ("via" if k in BACK else "base")
    for k in EXTRA
    for s in ("", "_rot1", "_rot2")
}
ARMS = prior.ARMS + tuple(ORIGIN)
FINGERPRINTS = {
    280197: (
        "8fa7c795f7c00bd869a3afb002b25956abbcaa6984f8f473d0fee2d0f1895ab2",
        "9614f3f43307aeff0218d9b1d55c3a02fa15923599a823cc0b94435e5c118525",
    ),
    280198: (
        "45b3872e5964e6892c9e5dacb1373a698a03895b2fe0688b9f18c06f535fd557",
        "e67aa26596afe78aab1afeafec6c354ebba085eaf27ac2dd25c33afaede448d9",
    ),
}
RULES = prior.RULES | {
    "seed": SEED,
    "arms": list(ARMS),
    "edits": list(EDITS),
    "tests": list(TESTS),
    "multiplicity": MULTIPLICITY,
    "pairs": {k: list(v) for k, v in PAIRS.items()},
    "intervention": prior.RULES["intervention"].replace(
        "280194 and 280195", "280197 and 280198"
    ),
    "endpoints": prior.RULES["endpoints"].replace(".025/64 (16", ".025/112 (28"),
    "matched": "Within each context separately, take actual BF16 skip and attention hybrid displacements from the original MLP input. Match length to the other direction by scalar rescaling in float64 and rounding to BF16. Use the nearest norm of the initial scale or 16 bisection steps in [0, 2 * scale]. Require relative length mismatch <=5% and cosine with the intended direction at least 0.95. Zero change stops the run. Check exact controls for each realized start and dose. No filtering, including for near ties. Magnitudes are named by source, not sorted.",
    "local": "Test both directions of each matched skip vs attention difference at the two natural scales. For each input subtract the absolute difference of paired control effects and test raw effects too. Repeat independently, retaining all four ending and particle cells and both score and winner metrics. Report direct local contrasts separately even if upstream gate fails. For a local directional effect at a given length require matching term transfer and return effects vs both controls and its superiority over the competing direction, in both contexts, both metrics. For scale-independent local evidence require both lengths. To link this result to the whole chain additionally require the earlier reversible branch criterion plus same-list strict exchange and restoration with scaled component in both panels. Do not claim invariance at untested lengths.",
}


def rows():
    return prompts.make(SEED, FRAMES)


def contract_for(data, rules):
    text, ids = FINGERPRINTS[rules["seed"]]
    check(lab_plan.digest([prompts.render(r) for r in data]) == text, "prompt drift")
    return rules | {"rows": lab_plan.digest(data), "input_ids": ids, "sites": SITES}


def contract():
    return contract_for(rows(), RULES)
