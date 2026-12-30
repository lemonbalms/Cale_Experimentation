"""Replicate joint residual transfer on the still unseen 415 sample."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_filament as prev

ROOT, PRIOR, PANELS, FRAMES = prev.ROOT, prev.PRIOR, prev.PANELS, prev.FRAMES
NATIVE, FULL, SENSES = prev.NATIVE, prev.FULL, prev.SENSES
FAMILY = 4096
PROBES = {"5": ("5", "10", "back5")}
CONTROLS = (FULL, "5", "back5")
ARMS = (
    NATIVE,
    FULL,
    "1",
    "4",
    "5",
    "10",
    *(k + "." + s for k in CONTROLS for s in SENSES),
)
PLAN = {
    "version": 417,
    "prior": PRIOR,
    "arms": ARMS,
    "family": FAMILY,
    **prev.prev.GATES,
    "discovery": "After inspecting the 414 results, take the 0+2 stream pair (mask 5) into the still unseen shared 415/416 lists. Require the full-swap and forward and reverse gates from 414 for the pair. Compare directed switches with each isolated stream using paired exact signs. Match turns inside streams 0+2, keep fixed other streams. The complementary mask 10 restores streams 0 and 2 from the full swap.",
    "interaction": "Additionally require positive T(5)-T(1)-T(4) on every 24-pair block and at the .025/4096 exact stratified empirical bootstrap lower tail. T(0)=0 by construction. This tests superadditivity of discrete answer switches only. Record mean ending-logit gap loss interaction separately to distinguish threshold behavior. No percentage retention or interaction in internal computation inferred from this test.",
    "budget": "24 endpoints x (5 full + 9 pair + 11*8 secondary + 2 singles + 1 excess) = 2520. Shared prompts and unchanged 415 trunk. Neither 415 nor 416 is a replication of 417.",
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
