"""Transfer just the selected input to the late injection rows in live forward passes."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_phrase as prev
from experiments.cale.causal_stats import check

ROOT = prev.ROOT
SEED = 283159
PANELS, FRAMES = prev.PANELS, prev.FRAMES
PRIOR = "bc00ee47241919f8d19c1634c397b439080c00d9bae32a9982b9d51f0273be21"
TOKEN = "reply"
BLOCK = 1
WEIGHT = prev.WEIGHT
FAMILY = 4096
EDITS = ("native", "whole", "block", "rest", "axis", "residual", "plus", "minus")
HEADS = ("clean", "h5")
PLAN = {
    "prior": PRIOR,
    "seed": SEED,
    "token": TOKEN,
    "block": BLOCK,
    "frames": FRAMES,
    "weight": WEIGHT,
    "edits": EDITS,
    "heads": HEADS,
    "family": FAMILY,
    "input": "Use the 399 minimum rule without tuning, new 192 pairs, same 16 cells and all 399 eligibility requirements. Within each list change the selected instruction token, holding the other token and cue fixed. Both directions. Both list endings. Analyze J answers. Test positive selected-block and full d-t effects again with unrounded projection coordinates, for last within each fixed other word. Retain the other three blocks. Multiword or semantic generalization is not a prediction.",
    "transfer": "Capture x at the input of 38 attention injection matrix in the final position. Only replace inputs on edges to rows 2 and 4. Exchange the whole normalized x with its same-list opposite wording, only the selected block, or only the other three. Restore the original block and head and require exact original states at both layers. Compare against the entire change of wording, distinct from giving donor gains without the donor context.",
    "basis": "Project the selected block difference onto the unit direction w2-w4 restricted to that block, transfer just this vector or its orthogonal remainder. Controls rotate the projected vector in adjacent coordinate pairs in either direction. Match lengths before BF16 input rounding. Audit realized norms and angles, require aggregate RMS norm ratio within 5 percent and absolute cosine <=.05 for either control vs axis in every frame to claim dose specificity. Compare with whole block and record residual and zero counts. Do not treat the analytical direction in raw logits as evidence of score effects.",
    "rerun": "Keep native context and all parameters. Use the true BF16 injection module on changed normalized inputs. Recompute the downstream MLP at 38, attention and MLP at 39, mixer and full vocabulary. Do this with the native head and the adjacent-list head 5 exchange. Verify native, undo, prefix and 17-row batch permutation. No downstream clamps. Record both scores and strict wins.",
    "precision": "Retain the original 399 final-rounding diagnostic at .004*(|z2|+|z4|)+.0001. On the same inputs rerun just this linear map with BF16 reduced-precision reduction disabled, then reset immediately and verify live logits. Report failures on both, maxima and inter-kernel differences. The controlled output is diagnostic only and never propagated. Use the same 0.2 gross corruption guard for the analytic vs live logit gap as for all axes of 399.",
    "decision": "Orient effects toward the second word (report or Answer). On last cues separately in JB, JD and both backgrounds predict positive gain gap (2 minus 4) transfer, positive intact clean lead and J-minus-partner transfer, and positive increase of clean minus head-swapped effects in both scores. Require positive whole, block, whole minus rest, axis, axis minus each rotated control, block minus residual and axis minus residual in each direction. Test last minus first J-margin changes with the same contrasts. Also report and test both signs for the native wording and whole, block and axis. Require axis minus block equivalent within +/-0.03 gain units or +/-0.05 logit separately. Use the same contrasts for d (native logit gap before sigmoid) on last in addition to gain. A positive axis effect alone cannot establish mediation. For each head and direction compare strict wins of whole, block and axis vs native by both one-sided paired sign tests. All gates as 399, no pooling of repeated lists. A gain result does not license a claim of a mechanism at the answers.",
}


@lru_cache(maxsize=1)
def pairs():
    seen, full = prev.inventory()
    for x, y in prev.pairs():
        seen.add(frozenset(x[:-1]))
        full.update(map(frozenset, (x, y)))
    check((len(seen), len(full)) == (24640, 3264), "fresh lists")
    return prev.fresh(SEED, seen, full)


def partner(idx, token=TOKEN):
    check(token in ("verb", "reply") and 0 <= idx < 16, "frame")
    return idx ^ (4 if token == "verb" else 2)


def spec():
    return {
        "plan": lab_plan.digest(PLAN),
        "index": prev.spec()["index"],
        "prior": prev.spec(),
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
