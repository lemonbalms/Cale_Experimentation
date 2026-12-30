"""Select one attention and one post-attention write from the 541 AC1 split only."""

import json
import math

from experiments.cale import pivot_sorrel as parent
from experiments.cale.causal_stats import check

STEPS = parent.STEPS[:78]
NATIVE = (
    "d60d106fee417b5b03634e11516e05ee52797d562c1624d551b61f67cbdc96d0",
    "acac4a53dce2675a930f84e424be151dc64d479d7b83a58dbfe799a57c1ec5ff",
    "9f07a5702385ded3c95d44386e2b0a0ef5f164e78f81eca3fc7131aa4cdef8e1",
)
RULE = "AC1, last, 541 wordings 0 and 3. Project the wording difference of paired differences on the frozen P and full T. For each branch maximize the minimum across workers of the mean of the two additive shares in the terminal contrast. Earliest tie. Report signs, not evidence of use. No test items."


def select(workers):
    check(len(workers) == 3, "three independent shards")
    for j, w in enumerate(workers):
        check(
            w["native"] == NATIVE[j] and w["job"] == j and w["rule"] == RULE,
            "calibration provenance",
        )
        for path in ("P", "T"):
            terms = w[path]
            check(
                len(terms) == len(STEPS)
                and all(map(math.isfinite, terms))
                and abs(math.fsum(terms) - 1) < 1e-8,
                "additive calibration",
            )
    scores = [
        min((w["P"][i] + w["T"][i]) / 2 for w in workers) for i in range(len(STEPS))
    ]
    result = {}
    for suffix in ("a", "m"):
        i = max(range(int(suffix == "m"), len(STEPS), 2), key=scores.__getitem__)
        result[suffix] = STEPS[i]
    return {"sites": result, "scores": scores, "workers": workers}


if __name__ == "__main__":
    import sys
    from pathlib import Path

    root = Path(sys.argv[1])
    print(
        json.dumps(
            select(
                [json.loads((root / f"screen-{j}.json").read_bytes()) for j in range(3)]
            ),
            indent=2,
            allow_nan=False,
        )
    )
