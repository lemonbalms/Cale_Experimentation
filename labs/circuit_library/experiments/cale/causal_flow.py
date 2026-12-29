"""Intervene between two grammatically different prompts with identical answers."""

from experiments.cale import causal_suffix as screen

NAME = "flow-84"
SEED = 280132
BATCH = 8
weight = screen.weight
project = screen.project
ARMS = (
    "base",
    "noop",
    "send",
    "relay",
    "cut",
    "recover",
    "natural",
    "source_a",
    "source_b",
    "relay_a",
    "relay_b",
    "cut_a",
    "cut_b",
    "natural_a",
    "natural_b",
)
CONTROLS = ARMS[7:]
RULES = screen.RULES | {
    "seed": SEED,
    "arms": list(ARMS),
    "design": "Use only the no-끝 context. For each list, same number, option, direction, rank, ending and length. Exactly one particle token differs. Bidirectional transplants between 에서 and 부터, in the same forward batch for both prompts. 48 unseen lists, two 24-permutation panels. Score all prompts, even initial errors, before counting per-list conjunctions.",
    "primary": "Repeat suffix-83 no-끝 behavioral test under original 97.5% criteria. For each rank, ending and receiving suffix, predicted outcome is increased correct-minus-opposite for 에서 receiving 부터, negative of this for the reverse. On right require effects for source, relay, source minus cut, and natural transfer at L23, each over BOTH absolute controls. Also require signed right minus left effects positive for each, without requiring left reversals. Both panels and 97.5% lower bound positive (two ranks, 10000 paired draws). Test all cells, do not pool. Report rank-specific support under the same criteria on that rank, and overall only on a full joint pass. Require flow-84 and reflow-85 individually.",
    "path": "L19 post-layer copy only list and options (43 tokens). L23 post-layer relay induced change on options+tail (37 tokens) to clean or cut the same sites to clean on send. Reinsert cut signal and require exact source state and scores. Separately transplant natural paired L23 options+tail to distinguish direct availability from the induced relay. For each edit compare two rotations (257, 911 hidden coordinates, within tokens), BF16 difference norms matched to <3% relative error. Cut controls applied on send.",
    "individual": "For each right/left and ending/rank count among 48 exactly those pairs originally mirror on 에서 and correct on 부터. Require both receivers to reproduce opposite winners with send, relay and direct natural; cut returns BOTH to own original winners; recover exactly equals send. All source, relay and natural controls must keep original and both cut controls must keep swapped winners. Ties and other winners fail. Report cumulative counts, intersections across endings per rank, and both ranks+endings together, 1-based list indices. Claim consistent item-level evidence only with nonempty all-control intersection in both panels of each study (separately per rank, separately both ranks). No inference of necessity outside these interventions.",
    "next": "If mirror preference weakens but correct remains low, decompose logit shifts against each of the two interior distractors and identify their list positions. Any account of the distractor mechanism requires a fresh controlled intervention.",
}


def fresh(seed, name):
    return screen.fresh(seed, name, ("original",))


def rows():
    return fresh(SEED, "flow")


def contract():
    return screen.design.seal(rows(), RULES)
