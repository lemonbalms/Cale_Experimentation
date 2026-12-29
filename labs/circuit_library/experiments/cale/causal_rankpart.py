"""Test a rank contrast in the existing frozen four-way L19 source."""

import numpy as np

from experiments.cale import causal_crosscue as prior
from experiments.cale.causal_stats import check

NAME = "rankpart-94"
SEED = 280143
weight = prior.weight
project = prior.project
BATCH = prior.BATCH
PARTS = ("common", "side", "rank", "answer")
EQUAL = ("eqcommon", "eqside", "eqanswer")
TESTS = ("whole", "rank", "rest", "via", "cut")
CONTROLS = tuple(k + "_" + suffix for k in TESTS for suffix in ("a", "b"))
ARMS = (
    "base",
    "noop",
    "whole",
    *PARTS,
    *EQUAL,
    "rest",
    "rebuild",
    "via",
    "cut",
    "recover",
    *CONTROLS,
)
RULES = {k: prior.RULES[k] for k in ("model", "fit", "basis")} | {
    "seed": SEED,
    "tokens": prior.fit.HASHES[SEED],
    "arms": list(ARMS),
    "design": "Fixed R1 anchor. Raw L19 means A,B,C,D for R1,R4,L1,L4. Split A into common ++++ /4, side ++-- /4, rank +-+- /4, answer +--+ /4. These are contrasts in the experimental design, not assumed orthogonal in the model. No labels used for routing. Report all four recipients on the physical last-minus-first axis. Sign reversed for subtraction on 부터.",
    "test": "At L19 list+options apply R1 whole, each contrast, common/side/answer also rescaled to the rank norm, rest=whole-rank, rebuild=rest+rank. Test rank as the single preselected candidate. At L23 put only the rank-induced 37 option+tail states onto base, cut them back to base on the rank run, then recover. Check exact state and score restorations. Whole, rank, removal from whole, via and cut each have two token-wise rotations (257,911) from their actual background matched to within 3% per input.",
    "criteria": "Two panels of 24, all sign x ending cells, no filtering, paired stratified bootstrap 10000 draws, 98.75% two-sided, all lower bounds and both panel means positive. Four nested claims for R1. (1) natural and whole and rank and loss on removal positive, each edit above both absolute rotations. (2) also rank greater than each other component both raw and equal size. (3) given (1), via and cut shifts above zero and both absolute controls. (4) given (1), rank shift on R1 and L1 each greater than on both R4 and L4, and L1 above both absolute rotations. Each requires independent replication. Never interpret the algebra alone as a causal rank code.",
    "items": "On R1 require 에서 starts on first and 부터 on last. Both must swap for whole, rank and via, return on removal and cut, recover on rebuild and recovery. All controls must keep their background winners, no ties. Intersect across endings. Require at least one surviving item in both panels and on each cohort. Report attrition separately from score tests.",
}


def rows():
    return prior.fit.fresh(SEED)


def contract():
    return prior.fit.prior.screen.design.seal(rows(), RULES)


def split(raw):
    # Work on sums so adding back a factor is exact at BF16 midpoints.
    a, b, c, d = raw * 96
    parts = dict(
        zip(
            PARTS,
            (
                (a + b + c + d) / 4,
                (a + b - c - d) / 4,
                (a - b + c - d) / 4,
                (a - b - c + d) / 4,
            ),
            strict=True,
        )
    )
    check(np.allclose(sum(parts.values()), a, rtol=0, atol=1e-12), "factor sum")
    size = {k: float(np.sqrt((v * v).sum())) for k, v in parts.items()}
    check(all(np.isfinite(n) and n > 0 for n in size.values()), "degenerate contrast")
    eq = {
        "eq" + k: v * (size["rank"] / size[k]) for k, v in parts.items() if k != "rank"
    }
    rest = parts["common"] + parts["side"] + parts["answer"]
    values = {"whole": a, **parts, **eq, "rest": rest, "rebuild": rest + parts["rank"]}
    return {k: v / 96 for k, v in values.items()}
