"""Natural-pair discovery, held out from head and write-factor tests."""

from experiments.cale import lab_plan, preflight
from experiments.cale import paired_phrases as prompts
from experiments.cale.causal_stats import check

NAME = "phrases-114"
SEED = 280173
BATCH = 8
EDITS = ("all", "write", "f", "g")
ROT = ("rot1", "rot2")
ARMS = ("base", "noop", "replay", "rebuild") + tuple(
    name + tag for name in EDITS for tag in ("", "_rot1", "_rot2")
)
FINGERPRINTS = {
    280173: (
        "b5367b467f6071355f5d1a356125e9554efe2acdb091c8ac6cf2daa7e9bf46f0",
        "b70c4a99a2af11a450b1a102f294583dc1f1134c94b30472eeeed6180a133b4a",
    ),
    280175: (
        "8366e2ba2f0d49609ef8807319cdf312d1d62bb5ca988be45b31beb7079ee36b",
        "a0a6620fc2c2648c93c20f58c4ed444581e3a326c1200213a605ef902aeadfc6",
    ),
    280176: (
        "65c81792a9e751b60093846247186a65c8d244a2d8a9f6a3e189608d090a5663",
        "df8c10940d7a5c66420c306458b1641099deb45efd30e6f2a8308ec157f00b80",
    ),
    280178: (
        "e0441d230aa3bc31875e2d3ca7c7504f795ba46a0f38f80deae9b22305e326c1",
        "741e847c37874335f8bbe1b248fbdb3a1b6da033a317288accccf11733fdaad6",
    ),
}
SITES = "94eb4fc3862243b72a779c4ace1a8439f207603dbb50bf43a4f82cef92b28c50"
RULES = {
    "model": preflight.REVISION,
    "seed": SEED,
    "arms": list(ARMS),
    "batch": BATCH,
    "basis": None,
    "scope": "Exploratory natural-pair arm. Only start after both write trials when no same-sign factor has replicated on signal, logit and winner. No edits to L18, no use of a learned direction or answer labels. Do not attribute this natural exchange to the L18 ablation.",
    "input": "48 independent lists with balanced options. Six Korean frames including original, two endings per frame, 에서 and 부터 differ by one token. Same right-first answer for every pair. No filtering.",
    "intervention": "At L19 exchange same-list paired list and option states (all 43 sites), the aggregate gated write on these sites, f alone, or g alone; fix everything else. For each include two matched signed cyclic rotations of each realized update. Confirm exact BF16 reconstruction and double swap restoration before and after all subsequent layers and A-D logits.",
    "selection": "No transfer data for frame selection. On BOTH endings, both native suffixes must each have 5..43 strict correct out of 48 and each panel must have >=2 strict first-to-last native pairs (에서 picks first, 부터 picks last). Rank eligible frames by largest minimum distance from zero or full correctness across four cells, then maximum minimum eligible pairs across the four panels, then lowest frame number. If no frame qualifies, no unsaturated frame claim and no promotion.",
    "descriptive": "For every cell report all strict winners, ties, signed physical last-minus-first logits, and paired swaps. Strict exchange requires 에서 originally first, 부터 last, both choices reverse using intervention, all four rotated outcomes unchanged. Compare same-list exchange intersection across both endings and each panel. No confirmation claim from discovery samples.",
}


def rows():
    return prompts.make(SEED)


def contract_for(data, rules):
    seed = rules["seed"]
    check(
        lab_plan.digest([prompts.render(r) for r in data]) == FINGERPRINTS[seed][0],
        "phrasing drift",
    )
    return rules | {
        "rows": lab_plan.digest(data),
        "input_ids": FINGERPRINTS[seed][1],
        "sites": SITES,
    }


def contract():
    return contract_for(rows(), RULES)
