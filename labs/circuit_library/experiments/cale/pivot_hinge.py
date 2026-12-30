"""Test a frozen two-dimensional reading rule by editing the learned output weights."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_ruler as prev
from experiments.cale.causal_stats import check

ROOT = prev.ROOT
PRIOR = "e5e30ad1d78e77f375a76f37e3eea743620f79f09ebd44218112947f2cc552f6"
SEED = 283721
PANELS, FRAMES, MODES = prev.PANELS, prev.FRAMES, prev.MODES
EDITS = ("native", "remove", "plus", "minus", "all", "only")
SCOPES = ("full", "last")
FAMILY = 8192
PLAN = {
    "prior": PRIOR,
    "seed": SEED,
    "edits": EDITS,
    "scopes": SCOPES,
    "family": FAMILY,
    "samples": "288 independent pairs. All panels, both endings, first and last question baselines and both wordings as 403. Conditions selected before evaluating any of these lists. No filtering. AC is a cross-letter control, no axis trained on AC enters the projection.",
    "parameters": "For the 2048 x 128 layer 38 head 5 output projection block W, freeze the span U of the two labeled mean axes from 403 JB and JD, Gram-Schmidt JB then JD. P=UU^T. Edit W at every position in BF16. Remove= W-WP. Only= WP. All=0. Controls= W +/- R(WP), with R a paired-coordinate quarter turn on outputs. Thus identical pre-round norm of each edit to Remove for every input, independent of distribution. Store the original block separately from the model and recover it from that file. No weight export. Verify full source hash and entire native states and scores after undo. Check native permutation, unchanged read inputs, and swapped list alignment. Auxiliary last-only path takes the edited 38 last state and untouched 38 prefix. Verify the recombination against a direct position patch of the projection for Remove. Rerun layer 39 and full vocabulary in every case. Report the difference of scopes.",
    "dose": "For remove vs both controls check ratios within .05 and absolute normalized dots <=.05 for the matrix and for the actually rounded change in projection output at the final position on both clean and peer inputs in each frame, separate by question. Record fraction of paired squared separation in the frozen plane. Do not treat Only or All as dose controls. Counts of nonzero parameter changes and projected ranks describe BF16 realizations.",
    "outcomes": "Per panel, verb, wording keep both endings separate, each 96 pairs. Main response is the correct ending minus matched alternate logit loss on peer head substitution; measure last and last-minus-first using identical candidate labels, also clean margin, clean margin last-minus-first, requested lead and lead loss at last. For each metric and both scopes test native, remove loss, all loss, only loss, superiority of remove loss over both rotation losses, only minus all, only minus .8*native, .2*native minus remove response. Test equivalence of only to native and remove to zero to +/-.05 logits. Compare remove loss to corresponding AC endpoint (JB or JD aligned to AC by draw index as independent pairs, never pool shared AC), and compare full vs last scope remove loss within panel. Test both signs. Exact paired sign of clean wins for each edit vs native on both cues and both scopes.",
    "decision": "Require all eight J recipient cells eligible with both norm controls, both rotation advantages and positive native and removal losses on the primary and last-minus-first in a given scope. Distinguish clean score evidence by the same controls for clean margin and its cue contrast (no positivity required of native cue contrast). Relative sufficiency additionally requires only beats all and retains >80% while remove retains <20% on primary and cue. Separately test strict equivalence. Letter-specificity requires eligible AC and remove loss advantage over AC on both metrics in every cell. Partner replicates reported separately. No claim about accuracy from margin. No universality or causal claims on other tasks. Use the same four block and two-seed 1.2M bootstrap gates as 403 at .025/8192, sign tests with same bound.",
}


@lru_cache(maxsize=1)
def pairs():
    seen, full = prev.history()
    for x, y in prev.pairs():
        seen.add(frozenset(x[:-1]))
        full.update(map(frozenset, (x, y)))
    check((len(seen), len(full)) == (25504, 4992), "disjoint")
    return prev.fresh(SEED, seen, full)


def spec():
    return {
        "plan": lab_plan.digest(PLAN),
        "index": prev.spec()["index"],
        "prior": prev.spec(),
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
