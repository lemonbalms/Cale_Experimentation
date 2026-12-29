"""Freeze attention and cross the two contributions to the last block's output."""

from experiments.cale import causal_glyph as prior
from experiments.cale import lab_plan
from experiments.cale.causal_stats import check

NAME = "finalwrite-137"
SEEDS = (280201, 280205)
SEED = SEEDS[0]
BATCH = prior.BATCH
FRAMES = prior.FRAMES
SITES = prior.SITES
HEAD = prior.HEAD
ROT = prior.ROT
MIDDLE = prior.MIDDLE
ANCHOR = prior.ANCHOR
SPLITS = ("carry", "direct", "write", "content", "inject")
ORIGIN = {
    prefix + term + suffix: start
    for prefix, start in (("", "base"), ("r", "via"))
    for term in SPLITS
    for suffix in ("", "_rot1", "_rot2")
}
ORIGIN.update(join="base", rjoin="via")
ARMS = ANCHOR + tuple(ORIGIN)
EDITS = ("all", "via", "last", "cut") + tuple(a + t for a in ("", "r") for t in SPLITS)
IDENTITY = prior.IDENTITY
PAIRS = (
    ("direct_write", "direct", "write"),
    ("write_direct", "write", "direct"),
    ("content_inject", "content", "inject"),
    ("inject_content", "inject", "content"),
)
TESTS = ("native", *EDITS, *(prefix + k for prefix in ("", "r") for k, _, _ in PAIRS))
MULTIPLICITY = len(TESTS) * 4
LOCAL = {k: [k] for k in SPLITS} | {n: [a, n] for n, a, _ in PAIRS}
PATHS = SPLITS
FINGERPRINTS = {
    280201: (
        "feffdb2eee4b4bf3f222fbd2df03cb8643db609e7851a80c2e285c329b9ef027",
        "d3581b9d082c61a4b09af999950758288544e52e42bc8c1a5aaefe5c70e00a84",
    ),
    280205: (
        "aee05e5e509200b19a07e7706edb796db9b3de79c05d3a290a649544d110d8bf",
        "85695f8589008739f194bf6782faf2d251f98f8e01c051bb68cdb617e75d00bc",
    ),
}
RULES = prior.RULES | {
    "seed": SEED,
    "arms": list(ARMS),
    "tests": list(TESTS),
    "multiplicity": MULTIPLICITY,
    "design": prior.RULES["design"].replace("280199 and 280200", "280201 and 280205"),
    "site": "Repeat all, via, last, cut, carry. At last position of L39 let X=R+A with the original attention write A held fixed. Actual final state H=X+F(X)*G(X), where F is whole sparse MLP output and G is four injection coefficients. Compare inserting X1 only (direct), F1*G1 only (write), F1*G0 (content) or F0*G1 (inject) from carry into the original; repeat reversing R from V while holding V attention. BF16 sums/products must reproduce base, V and both carries exactly, including recomposition of both terms and final answer scores. No other token changed. Keep final nonlinear mixer live.",
    "controls": "Each carry intervention gets two actual norm matched signed permutation controls at X. Component transfers each get two such controls at H. Prefix, overlap, reconstruction of both native and counterfactual states, replay and complete reinsertion must agree exactly. Compare direct vs write and content vs inject only at their observed magnitudes, subtract each absolute difference of control effects. Do not infer dominance at equal norm. Save final states for later interventions on the same mixer.",
    "metric": prior.RULES["metric"].split("code_other")[0]
    + "Test both directions of the direct/write and content/inject contrasts.",
    "decision": prior.RULES["decision"].split("Code attribution")[0]
    + "Individual branch claims require both carry and branch. Superiority additionally requires the corresponding comparison on both directions. For a path require all, via, last, cut, carry and branch plus their controls in the same manner as glyph-135, with strict all on the same lists additionally required for full path. Also tabulate four-arm interactions descriptively. Do not transfer a path claim across tasks.",
}


def rows():
    return prior.generate(SEED)


def contract_for(data, rules):
    text, ids = FINGERPRINTS[rules["seed"]]
    check(
        lab_plan.digest([prior.prompts.render(r) for r in data]) == text, "prompt hash"
    )
    return rules | {"input_ids": ids, "sites": SITES, "rows": lab_plan.digest(data)}


def contract():
    return contract_for(rows(), RULES)
