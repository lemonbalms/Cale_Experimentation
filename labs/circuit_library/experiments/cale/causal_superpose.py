"""Cross the two independently induced displacements with their interaction at L21."""

from experiments.cale import causal_midway as prior
from experiments.cale import lab_plan
from experiments.cale import paired_phrases as prompts
from experiments.cale.causal_stats import check

NAME = "superpose-121"
SEED = 280181
FRAMES = prior.FRAMES
BATCH = prior.BATCH
ROT = prior.ROT
FIRST = prior.FIRST
FORWARD = ("via", "all", "sum", "residual")
BACK = ("undo_sum", "undo_residual")
EDITS = FORWARD + BACK
TESTS = EDITS + ("advantage",)
ARMS = ("base", "noop", "replay", "rebuild", "recompose") + tuple(
    k + s for k in EDITS for s in ("", "_rot1", "_rot2")
)
SITES = prior.SITES
FINGERPRINTS = {
    280181: (
        "3da396691155733abda8227170c8d232196af0f502e48290cff0ed10536e8b51",
        "a7e3f6abffe5307ef7cf5eccfa41a8ffc4e99c78da2fdbc826694aad52619df0",
    ),
    280182: (
        "8b76d454d0a8c2e091dc8908826d191179f6f71b267fe07abeca1353f1cd0093",
        "fb34c12d5c865ea8a366c7abdcebd659c94233686223c4857d8bb6f35ce1f2c9",
    ),
}
RULES = {
    "seed": SEED,
    "model": prior.RULES["model"],
    "frames": list(FRAMES),
    "batch": BATCH,
    "arms": list(ARMS),
    "early": list(FIRST),
    "design": "Not a retest of failed cut necessity. For both phrasings under 119/120 conditions, at the L21 choices take states B (clean), L (L19 list swap), O (L19 choices swap), D (both). Form A=(L-B)+(O-B), I=(D-B)-A in float64. Only 24 L21 choices in clean receive D (via), B+A (sum), or B+I (residual). Starting at via remove A or I. Round once to BF16. Reassemble B+A+I and require exact replay of via, both reverse identities, double swap, noop, clean restoration at every remaining layer and A-D scores. Retain direct whole L19 swap. No claim of equivalence between A and D-B.",
    "geometry": "On all lists report ||A||, ||I||, ||D-B||, ||I||/||D-B||, cosine(A,D-B), cosine(A,I), relative realized BF16 error for both edits. Describe separately by frame, ending and particle. Norms and cosines are observational. Interpret only realized changes. Fail on zero length or nonfinite geometry.",
    "primary": "As 119/120. Native 부터 minus 에서 positive. In both endings, particles, cohorts separately, test physical last minus first gap and signed winner (+1 last, -1 first, 0 other/tie). On 에서 edited minus clean, 부터 reverse. For removals compare via minus edited. Each raw effect and each minus absolute per-list effect of two signed token-norm-matched rotations from own start must pass. Advantage is sum versus residual, controls are paired differences of corresponding forward rotations and of corresponding removal rotations. Seven contrasts x two endpoints x two frames. Bootstrap seed 291953, 100000 common paired draws within 24+24, corrected lower quantile 0.025/30, ten decimals and both panel means strictly positive.",
    "gates": "Both full and via must replicate strict transfer before interpreting parts. Per forward edit require each panel has same-list native first/last and swapped last/first on both endings with all rotations unchanged. Removal requires strict via, both original choices recovered and removal controls retaining via. Require both endpoints for each edit. To claim same-item dependence on the sum also require strict via, sum and undo_sum on at least one common list per panel. Do not equate failed interaction with absence or a processing state with parameter storage.",
}


def rows():
    return prompts.make(SEED, FRAMES)


def contract_for(data, rules):
    text, ids = FINGERPRINTS[rules["seed"]]
    check(lab_plan.digest([prompts.render(r) for r in data]) == text, "prompt drift")
    return rules | {"rows": lab_plan.digest(data), "input_ids": ids, "sites": SITES}


def contract():
    return contract_for(rows(), RULES)
