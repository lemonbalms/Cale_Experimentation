"""Freeze matched single-column and input exchange tests before inspecting responses."""

from experiments.cale import lab_plan
from experiments.cale import pivot_quill as p
from experiments.cale.causal_stats import check

TOKENS = [
    "4a6063c3b913a88955d50eda06e910e98518ddae4e4ed37bb36463e9b475799f",
    "efa35aa1eeb3d86f6e9124102c4487a70436b9323efc72ef48185a2787d6787f",
    "a95bd98ef73e29b586528bfdaea6c6eb104c0f3ceb667591b47a532ed094126e",
]
SINGLES = tuple(f"{tag}{i}" for i in range(p.N) for tag in ("rank", "pair"))
SWAPS = ("swap", "swap_control")
ARMS = (*p.ARMS, *SINGLES, *SWAPS)
PLAN = {
    "primary": lab_plan.digest(p.PLAN),
    "timing": "Additional tests fixed during the forward pass before inspecting either test outputs or channel ranks. Never change the primary criteria.",
    "tokens": TOKENS,
    "arms": ARMS,
    "single": "For each selected column, zero that exact column alone and repeat for its individually paired comparison. Require positive loss in last letter vs three alternatives and larger loss than its matched control. Require both instructions and both panels for this alphabet and <=3% weight norm mismatch individually. Report every rank. This does not imply an effect on top choice.",
    "exchange": "Swap the 16 selected activated inputs for the next member cyclically within each randomly ordered quartet. Leave weights and all remaining inputs unchanged. Repeat for the 16 matched inputs. Compare the rise in donor minus recipient logit and the decrease in requested lead against zero and matched. Require matched aggregate matrix sizes. Report actual movement, do not infer matched activations.",
    "budget": "8 groups x (4 projection + 6 column + 4 union + 4 role + 32 single + 4 exchange) = 432 tests within family 512. Each group is one original/alternate last instruction, one panel and one alphabet. The paired first instruction supplies the role comparison. Require both union loss vs clean and union-only benefit vs zero for both relative and requested gaps.",
}


def choose(scores, norms):
    check(len(scores) == len(norms) == 512, "channels")
    order = sorted(range(512), key=lambda j: (-scores[j], j))
    top = order[: p.N]
    pool = set(order[64:])
    controls = []
    for j in top:
        k = min(pool, key=lambda k: (abs(norms[k] - norms[j]), k))
        controls.append(k)
        pool.remove(k)
    return top, controls
