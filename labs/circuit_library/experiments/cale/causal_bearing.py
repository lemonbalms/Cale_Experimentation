"""Direction, length and orthogonal content at the L21 option line."""

from experiments.cale import causal_midway as prior
from experiments.cale import lab_plan
from experiments.cale import paired_phrases as prompts
from experiments.cale.causal_stats import check

NAME = "bearing-123"
SEED = 280183
FRAMES = prior.FRAMES
BATCH = prior.BATCH
ROT = prior.ROT
FIRST = prior.FIRST
FORWARD = ("via", "all", "sum", "turn", "resize", "along", "across")
BACK = ()
DIRECT = ("to_turn", "to_resize")
EDITS = FORWARD + DIRECT
ARMS = ("base", "noop", "replay", "rebuild", "recompose") + tuple(
    k + s for k in EDITS for s in ("", "_rot1", "_rot2")
)
SITES = prior.SITES
FINGERPRINTS = {
    280183: (
        "1139624c8dc64e1f1eed02242784d4d42b3d0dca5f6f5d1ca668e1024fc26444",
        "324dde4ff89c09e4524537e64d4869fe9ccb61ada8a69e2d11fa5ed133f1f46e",
    ),
    280184: (
        "48daf72c29db902977a8e24073986db78e9f5f4b26b88e5d435c9e45114e54f9",
        "a675e5d6436085a48dab4f1209a840ca4272e05869814818cda085450b7d656d",
    ),
}
TESTS = EDITS + ("closer_turn", "closer_resize", "along_over_across")
MULTIPLICITY = 48
UNSIGNED = ("closer_turn", "closer_resize")
RULES = {
    "seed": SEED,
    "model": prior.RULES["model"],
    "frames": list(FRAMES),
    "batch": BATCH,
    "arms": list(ARMS),
    "early": list(FIRST),
    "geometry": "Separate 280183 and 280184. No filtering. Repeat L19 list+option exchange and isolated donors. At L21 choices B baseline, V joint minus baseline, A sum of isolated deltas. Treat all 24 positions as one vector. Cross V or A direction and norm: V, A, T=V*norm(A)/norm(V), S=A*norm(V)/norm(A). P=projection of V onto A, Q=V-P. Inject each from B only. Compute geometry in float64, round once to BF16 and report relative errors and token lengths. Recompose P+Q and require exact V replay, clean restoration and direct endpoint identities through L39 and scores.",
    "control": "Two independently checked signed coordinate permutations per edit from its actual starting state, same realized token norms. Direct T-S and S-T use rotations from S and T respectively. Also test P versus Q using paired differences of base rotations. Separate movement from fidelity to the actual V result. Fidelity gain is absolute error before minus after direct T or S substitution, using the same starting state for its two rotations. No gain from a simple sign reversal for this absolute error.",
    "endpoints": "As 121/122, for each phrasing independently native 부터 minus 에서 positive, physical last minus first logit gap and signed winner (+1 last,-1 first,0 other/tie). Toward the donor means edited minus start on 에서, reverse on 부터. Fidelity gains use positive on both. Retain both endings, particles, panels and studies separately. Compare each effect and its excess over each absolute per-list control. 12 contrasts x 2 phrasings x 2 endpoints; shared stratified bootstrap seed 291953, 100000 paired resamples in 24+24, require strictly positive panel means and lower 0.025/48 quantile rounded to ten decimals. No reselection.",
    "decision": "Transfer claims require both endpoints, at least one same-list bidirectional first/last reversal across both endings and all four rotation choices unchanged per panel, and strict V and whole exchange on each cohort. Dominance between T and S additionally requires strict transfer by the proposed winner, direct signed gain and direct fidelity gain on both endpoints and at least one common V and winner strict item per panel. A result falling short is not an equivalence or null claim. Do not equate direction with a storage site or trace a partial path solely because one score passes.",
}


def rows():
    return prompts.make(SEED, FRAMES)


def contract_for(data, rules):
    text, ids = FINGERPRINTS[rules["seed"]]
    check(lab_plan.digest([prompts.render(r) for r in data]) == text, "prompt drift")
    return rules | {"rows": lab_plan.digest(data), "input_ids": ids, "sites": SITES}


def contract():
    return contract_for(rows(), RULES)
