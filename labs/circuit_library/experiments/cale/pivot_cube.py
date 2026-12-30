"""Factor the two-word change into six inputs to the final computation."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_lexeme as prev
from experiments.cale.causal_stats import check

ROOT = prev.ROOT
SEED = 283327
PANELS, FRAMES = prev.PANELS, prev.FRAMES
PRIOR = "8d198a6d6fe2995f098ace01a61bd4282e75ec7da8ab8811fca6449e1ae7e0e2"
INJECTION = prev.WEIGHT
OUTPUT = "4ba3386f55e836b3ffb1dcaeb21193b02972d995ef3e4f8ac189d495679592f0"
SITES = ("head", "even", "others", "odd", "state", "prefix")
MODES = ("clean", "swap")
CONTROLS = ("plus", "minus")
FAMILY = 4096
PLAN = {
    "prior": PRIOR,
    "seed": SEED,
    "sites": SITES,
    "modes": MODES,
    "parameters": [INJECTION, OUTPUT],
    "control_labels": CONTROLS,
    "family": FAMILY,
    "subjects": "New 192 disjoint six-item pairs. Same 16 cells, eligibility (strict >=80/96, each block >=17/24 with positive mean lead, both endings, cues and wordings), exact rotations and terminal replay as 400. Match the same six letters across wordings. First cue is a specificity control. Main endpoint uses the J-ending rows, the other endings must be reported separately.",
    "cut": "At the last position of layer 38 interchange the 128 inputs of head 5 immediately before out_proj, the 2 and 4 injection gains, all other 31 heads, gains 1 and 3, and the entering residual. Use the native residual as the substrate for each of the first 16 combinations. Rerun MLP38. Independently choose the preceding 63 states entering layer 39. Require no PLE and equal position variables. Rerun all final-token operations. Never exchange third-party lists between wordings. For each cell also substitute the opposite final-letter list's head 5 in its assigned wording, preserving all other sources. Restore head and gains after exchange, verify complete native states and scores. Cross-validate all-Answer and all-Reply endpoints via rotation. Preserve exact native prefixes on all interventions.",
    "cube": "For each of 64 masks a set bit denotes Answer. Define loss as clean minus peer-head score. Main score is J minus partner, also report requested lead, ties and wins and clean baselines. Take Reply minus Answer. Decompose each paired total by averaging each factor's marginal over all 720 orders (Shapley). Also keep all 32 paired marginal contrasts per factor and report first/last edge, ranges and full factorial interactions. Derive a three-factor cube by grouping all bits except 1 and 2 into context. Test head, gains, both jointly, and remaining context at both backgrounds as well as every single site at each background. Report the two-factor interaction with and without context. A context effect need not be exclusive downstream reading.",
    "controls": "On each native host independently add to its original head 5 a plus or minus paired-coordinate 90 degree rotation of the across-wording head displacement. Intervene for both clean and peer. Check measured length ratios and normalized absolute dot product at most .05 away from ideal in aggregate per frame. Test oriented head-transfer loss drop vs each control at matching native backgrounds. Test the lead, but do not use it to rescue the primary contrast.",
    "decision": "Per panel and verb use native loss in each wording, total drop, Shapley allocations, first and last single edges, joint head+even edges, grouped context edges and matched head comparisons. Evaluate both signs for each contrast in last-cue J margin loss, last-cue lead loss, last clean lead, and for last minus first J margin loss. For the six allocations also compare every ordered pair on last-cue J loss. Require the positive total, allocation, both positive single edges, and last minus first on all three for a site to be called a consistent contributor. For head also require both controls both directions and doses. Other sites remain candidates pending matched controls. Test orientation of paired strict wins in both directions for native peer loss per wording, and clean single, joint and whole transfers per host. No pooling of repeated lists. Report any negative or failed contrasts. No accuracy inference from logits.",
    "selection": "Select the factor with largest minimum mean allocation on last-cue J margin loss across four panel by verb cells, ties by site order. This is exploratory for an independent test, even on failure. Use 4x24 paired block means and two one-sided 1.2M stratified bootstrap lower bounds strictly above zero at .025/4096. Exact paired sign for strict wins, same threshold.",
}


def history():
    seen, full = prev.prev.inventory()
    for row in prev.prev.pairs() + prev.pairs():
        seen.add(frozenset(row[0][:-1]))
        full.update(map(frozenset, row))
    check((len(seen), len(full)) == (24832, 3648), "history")
    return seen, full


@lru_cache(maxsize=1)
def pairs():
    return prev.prev.fresh(SEED, *history())


def score_key(mask, mode):
    return f"{mask:02d}.{mode}"


def mask_for(host, local, swap_state=False):
    check(host in (0, 1) and 0 <= local < 16, "source bits")
    return (63 if host else 0) ^ local ^ (31 if swap_state else 0)


def spec():
    return {
        "plan": lab_plan.digest(PLAN),
        "index": prev.spec()["index"],
        "prior": prev.spec(),
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
