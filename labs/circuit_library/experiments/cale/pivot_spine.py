"""Trace the effects of a residual swap through live or frozen downstream writes."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_filament as prev

ROOT, PRIOR, PANELS, FRAMES = prev.ROOT, prev.PRIOR, prev.PANELS, prev.FRAMES
NATIVE, FULL = prev.NATIVE, prev.FULL
FAMILY = 4096
SOURCES = (FULL, "axis")
BITS = (1, 2, 4)
CONTROLS = ()


def arm(k, m):
    return k if m == 7 else f"{k}.live{m}"


ARMS = (
    NATIVE,
    *(arm(k, i) for k in SOURCES for i in range(8)),
    *(k + ".prefix" for k in (NATIVE, *SOURCES)),
)
PLAN = {
    "version": 416,
    "arms": ARMS,
    "family": FAMILY,
    "prior": PRIOR,
    "source": "Reuse exactly 415 prompts, bypass edits and unmodified trunk. No independent replication claimed between 415 and 416. Confirm overlapping scores exactly. Same baseline and families of matched controls. A transfer claim requires the corresponding 415 forward gate.",
    "path": "At 38/63, examine full bypass swap and the locked projected swap. Independently let three recipient writes respond (1=MLP38, 2=attention39, 4=MLP39), otherwise clamp contribution including gain to its original value. Always keep the changed skip. Replay with all writes open and verify restoration. Compare peer 39 prefix at native and each fully open swap. Prefix identity is not a matched rotation.",
    "tests": "T and C as 414. Paired exact directional signs and four positive block counts, .025/4096. Compare T on last and C on last (signs both ways) for all open vs closed, all open vs clamping each single, opening each single vs closed, and prefix at open vs original prefix. Separately test last T over baseline and over first T, and correct loss on last for each all-closed bypass. Test prefix at native vs native (T and C both signs). For each closure require T drop and recovery of correct to infer its contribution. Report order-averaged T and gap allocations. All eight endpoint cells required. No claim of equivalence from non-rejection.",
    "budget": "24 endpoints x (2 sources x (8 comparisons x 4 signs + 3 closed) + 4 native prefix) = 1776. Closed-path transfer requires all three signs, same first retention as 414, and source gate. Does not imply sufficiency in the absence of unchanged downstream computations or uniqueness.",
}
pairs = prev.pairs


@lru_cache(maxsize=1)
def spec():
    past = prev.spec()
    return {
        "plan": lab_plan.digest(PLAN),
        "prior": past,
        "index": past["index"],
        "pairs": past["pairs"],
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
