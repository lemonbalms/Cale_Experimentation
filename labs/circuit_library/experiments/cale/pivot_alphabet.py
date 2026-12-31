"""Freeze a parameter-level test before reading any newline study outcomes."""

import json
from itertools import product

from experiments.cale import lab_plan
from experiments.cale import pivot_newline as source
from experiments.cale.causal_stats import check

ROOT, READS, CELLS = source.ROOT, source.READS, source.CELLS
# The trace verifier checks the full frozen parent ranking, even for a head-7-only edit.
HEADS = source.HEADS
spec, encode, words, rival, position = (
    source.spec,
    source.encode,
    source.words,
    source.rival,
    source.position,
)
FAMILY, DRAWS, SEED = source.FAMILY, source.DRAWS, 778670
STATES = ("restore", "cut", "only", "lower", "peer", "shift", "scaled")
CONTROLS = STATES[3:]
VIEWS = ("none", "all", "late", "no_late")
CORNERS = tuple(product((0, 1), source.BINARY, VIEWS))
RANK, SHIFT = 25, 79


def arm(edit, q, k, v):
    if edit == "restore":
        return source.arm(7, q, 0, k, v)
    return f"{edit}-{q}-{k}-{v}"


NAMES = tuple(arm(e, *corner) for e in STATES for corner in CORNERS)
EFFECTS = ("put", "back", "whole", "gap", "margin")
TESTS = ("positive", "loss", "halfLost", "retained", "halfRetained", *CONTROLS)
TAILS = 48 * len(READS) * len(EFFECTS) * len(TESTS) * 2
PLAN = {
    "study": 670,
    "parent": lab_plan.digest(source.PLAN),
    "states": STATES,
    "corners": CORNERS,
    "rank": RANK,
    "shift": SHIFT,
    "effects": EFFECTS,
    "tests": TESTS,
    "tails": TAILS,
    "seed": SEED,
    "670": "Reuse every study 664 prefix after validating its hash. Same questions and unchanged placement. No fitting. Head 7 at layer 35 last position. Construct a 25-dimensional basis U by reduced QR of the transposed 25 A-Y versus Z vocabulary row differences times the head output columns W. Cut W U U^T from W. Also keep only W U U^T. Apply actual BF16 operators at the final position only, not across all token positions. Verify full restored weights loaded from a private pack, identical projected input checks, and exact restored vocabulary measurements against the 16 shared 664 corners.",
    "671": "Controls with the same 25-dimensional design: a-z, uppercase basis from sibling 6, rotate the candidate by 79 input coordinates, and rotate with rescaling to equal Frobenius edit within 1% after BF16 cast. Report overlaps, edit sizes and realized output perturbations separately. Matching weight norm does not match activation norm. Measure put J(all,late), back J(all,all)-J(all,no_late), whole J, native target minus rival gap and target versus best other token margin. Each requires original positive, positive loss on cut exceeding half original, only positive exceeding half original, and all controls above cut. Compare by item. No inference from a direct local projection alone.",
    "672": "Primary live put and back. Fixed-MLP check. Separately test gap and margin on unexchanged inputs. Report all original, edit and restoration same-item wins/losses including equal-end and partial failures. Use parent eligibility per condition. Both tails for each contrast with the parent quarter, effect and sign gates, p<0.025/524288. Keep all 16 per unequal panel separately. 10000 bootstrap draws by stem within block. Require parent V localization for a full path claim. No independent replication claim relative to 664. All values from the same prompts.",
}
check(TAILS + source.TAILS + source.PAIR_TAILS <= FAMILY, "family")


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "source": spec()["plan"],
                "plan": lab_plan.digest(PLAN),
                "names": lab_plan.digest(NAMES),
            },
            indent=2,
        )
    )
