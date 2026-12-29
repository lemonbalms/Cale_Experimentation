"""Fit exactly one fixed hidden-state contrast on separate right-first examples."""

from experiments.cale import causal_flow as prior

NAME = "template-88"
SEED = 280137
BATCH = 8
weight = prior.weight
project = prior.project
ARMS = ()
RULES = {
    "seed": SEED,
    "model": prior.RULES["model"],
    "design": "48 entirely separate lists. Both endings x two particles, without 끝. Capture the unmodified output after L19. Use only right rank 1 for fitting; other ranks and sides forwarded for matched layout and discarded. Never look at output logits or accuracy. No weight training.",
    "fit": "For each training list and ending subtract 에서 from 부터 on the 43 post-L19 list and option tokens at aligned offsets. Sum per shard in float64 on CPU, then average across all 96 pairs. Flatten jointly: ONE vector across all 43 tokens, all hidden coordinates, fixed magnitude and orientation. Never normalize per slot, permute by rank or use answer labels. Commit its byte digest before inference on fresh lists.",
    "hypotheses": "Can a single direction shared by independent lists and both endings transmit and remove the effect? Distinguish projection using a paired donor from adding the fixed mean without a donor. Test generalization to rank four separately. Matched orientation controls and left-side contrasts, cut, reinsert, and replicate independently.",
}


def rows():
    return prior.fresh(SEED, "template")


def contract():
    return prior.screen.design.seal(rows(), RULES)
