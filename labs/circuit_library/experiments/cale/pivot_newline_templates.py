"""Post hoc prompt alignment audit. This runs no model and scores no examples."""

import json
import sys
from pathlib import Path

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_newline as p
from experiments.cale import pivot_plan as task
from experiments.cale.causal_stats import check

# Keep the quantifiers grammatical: "just one" and "a single" vary as a unit.
SLOTS = (
    ((16,), "From", "In"),
    ((18,), "list", "sequence"),
    ((21,), "state", "print"),
    ((24,), "item", "letter"),
    ((25,), "exactly", "only"),
    ((27,), "Reply", "Respond"),
    ((29, 30), "just one", "a single"),
)
FULL = (1 << len(SLOTS)) - 1
ENDS = (0, FULL)
PROBES = (*ENDS, *(end ^ (1 << i) for end in ENDS for i in range(len(SLOTS))))


def frame(mask):
    check(type(mask) is int and 0 <= mask <= FULL, "mask")
    a, b, c, d, e, f, g = [s[1 + ((mask >> i) & 1)] for i, s in enumerate(SLOTS)]
    return f"{a} the {b} below, {c} the {{}} {d} {e}. {f} with {g} uppercase letter."


def audit(encode):
    check(tuple(frame(n) for n in ENDS) == p.FRAMES, "original frames")
    grid = [encode(frame(n)) for n in range(FULL + 1)]

    def differences(a, b):
        return tuple(i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y)

    edges = 0
    for n, (first, last) in enumerate(grid):
        check(
            len(first) == len(last) == 64 and differences(first, last) == (23,),
            "cue alignment",
        )
        for seq in (first, last):
            check(
                tuple(i for i in range(23, 64) if seq[i] == 198) == (34, 38, 58, 61)
                and seq[40:56:3] == [ord(c) - 33 for c in "ABCDEF"],
                "fixed positions",
            )
        for i, (sites, _, _) in enumerate(SLOTS):
            neighbor = n ^ (1 << i)
            if neighbor > n:
                check(
                    all(
                        differences(x, y) == sites
                        for x, y in zip(grid[n], grid[neighbor], strict=True)
                    ),
                    "wording alignment",
                )
                edges += 1
    return {
        "templates": len(grid),
        "prompts": 2 * len(grid),
        "oneFactorEdges": edges,
        "pairedChecks": edges * 2,
        "endpointMasks": PROBES,
        "tokens": lab_plan.digest(grid),
    }


def run(packed):
    tokenizer = preflight.check_tokenizer(packed)
    p.lines.verify_tokens(tokenizer)
    return audit(
        lambda text: task.encode(tokenizer, "ABCDEF", ((text, ("first", "last")),))
    )


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), sort_keys=True, allow_nan=False))
