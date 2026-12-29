"""Frozen two-table edits of the input code, paired with existing native scores."""

import json

from experiments.cale import lab_plan, preflight
from experiments.cale import recombine_plan as source

TABLES = ("token", "ngram")
WEIGHTS = (
    "token",
    "ngram",
    "joint",
    "undo",
    "token.n0",
    "token.n1",
    "ngram.n0",
    "ngram.n1",
)
PATHS = (
    "block",
    "block.n0",
    "block.n1",
    "keep",
    "keep.n0",
    "keep.n1",
    "near",
    "rescue",
    "revert",
)
ARMS = WEIGHTS + PATHS
SEEDS = (291981, 291982)
RULES = {
    "revision": preflight.REVISION,
    "inputs": {str(s): signature for s, signature in source.SIGNED.items()},
    "native": lab_plan.digest(preflight.read(source.ROOT / "recombine-native.json")),
    "timing": "After examining 206/207 residual transfer and 208/209 native eligibility, while 208 runs, before opening any 208/209 intervention scores. The two existing cohorts are disjoint lists. This secondary test reuses these lists.",
    "question": "Does the printed label enter mainly via ordinary token embeddings or via the separate bigram/trigram table read at decoder index 1? Does the ordinary input edit propagate through the two label positions at the output of layer 23?",
    "pairs": {"left": "AB", "right": "CD"},
    "units": "Same 94-token templates as recombine. Swap only the chosen pair. Derive a fixed involution per table and pair solely from token addresses in the first eight inputs of seed 280340. Apply the same weight rows everywhere across all four seeds. No prompt edit. Do not swap the readout. No target-dependent edits.",
    "caveat": "The first label includes a bracket in its token. Left/right also differ in position and letter identity. Attribute nothing solely to tokenization. Ngram rows can be shared outside this finite support.",
    "cpu": "Use actual model lookup indices and BF16 rows, checked against raw shards. Require complete coverage, no conflicts even with unedited positions, independent nonempty row sets for the two pairs, exact output of both lookup tables against the intact peer and exact inverse for every input. This certifies equivalent inputs, never a separate measured forward score.",
    "arms": list(ARMS),
    "controls": "Two independent fixed signed permutations of each weight-row displacement (PCG64 seeds in order, row and table specific). Apply in BF16, verify per-row norm error <= 0.01 and abs cosine <= 0.40. Also edit the irrelevant pair and use two matched displacement controls plus the other pair at layer 23. Preserve the ordinary decoder and all downstream computations.",
    "control_seeds": list(SEEDS),
    "prediction": "Ordinary token rows alone favor the exchanged label more strongly and reconstruct the joint counterfactual more closely than ngram rows alone. Ngram-only preserves the original. Restore ordinary rows in the joint arm by direct assignment to obtain the ngram-only arm. Only the ordinary edit has a registered layer-23 path test.",
    "scoring": "For every receiver, keep both side edits. The queried side is known from the prompt. Use target minus strongest rival and signed unique win, and distances as in recombine. Require positive exchanged preference for token and joint, original preference for ngram, and original preservation on irrelevant edits. Require token to beat base, ngram, each of the four directional controls and irrelevant token in exchanged preference and closeness to the intact swapped peer. Require ngram to beat token and joint in original preference and closeness to base.",
    "path": "After the token-only weight edit, block the two physical labels at the output of 23 or keep only them. Require positive original preference for block and exchanged preference for keep. For block require smaller distance to base than token, near, and both block controls. For keep require smaller distance to token and the swapped peer than base, block and both keep controls. Require exact four-logit replay of native and undo, block+rescue vs token, keep+revert vs native. Report joint-vs-natural deviations even if small. If joint scores differ from natural, withhold attribution.",
    "test": "Two disjoint 96-list cohorts, 32 cells per list, no filtering. For every required contrast use recombine placements pooled and each queried pair, four panel means positive and one-sided lower bound positive at 0.025/1024 from the same 100000 paired stratified list redraws. Both cohorts must pass. Reject a failed claim without switching to an unregistered alternative.",
    "limits": "Only learned input rows for letters in this prompt family. The input representation is not the algorithm that determines the queried number. Effects of token-only and ngram-only are paired under exchanging the receiver and peer, not independent replications.",
}


if __name__ == "__main__":
    print(json.dumps(RULES, indent=2, allow_nan=False))
