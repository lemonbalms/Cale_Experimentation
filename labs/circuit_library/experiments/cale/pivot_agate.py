"""Calibration on the archived 421 list identities, with no fitting on a new prompt."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_parallax as prev
from experiments.cale.causal_stats import check

ROOT, PRIOR, NATIVE, FULL = prev.ROOT, prev.PRIOR, prev.NATIVE, prev.FULL
ARMS = (NATIVE, FULL, "core")
INDICES = tuple(i for i in range(24) if i >= 16 or (i // 8 == 0) == bool(i % 2))
ARCHIVE = (
    "92bdb9a0542241f6858b1c59e28c0044de8db8d707e770f7dc3ed7b92f0531f5",
    "6b770240a63c4d899861ccd191375bca857e372ea827332f512172d98f52300d",
    "d69f54cb1cd5ae7593a20254e4f39ddd2f998c2a9f353ce64ae6282c4733fb5e",
)
PLAN = {
    "version": 423,
    "archive": ARCHIVE,
    "indices": INDICES,
    "sample": "Replay only the 16 frames of 421 with B or D as the requested letter, all 96 groups. Require identical tokens for the source and bit-exact archived strict scores, letter logits and top two in native, full peer, core peer, and core with three clamped writes. Save only sums of final 2048 dimensional states over 32 synthetic prompts per worker, frame, requested letter, and readout. No checkpoints or row values.",
    "fit": "Span all 32 non-centered native means, one per frame and answer. Subtract the orthogonal projection onto that span. Freeze three normalized residual directions: the 414 predicted B-D reader, the 421 mean oriented clean minus clamped core and clean minus live core, using only end-only last questions across four wordings for the two responses. Reverse subtraction on D. No fitting to transfer successes. Also retain original 414 axis. Require nonzero directions and full rank, else halt. No per-prompt correction. For controls rotate each candidate on adjacent coordinates and remove the clean span and all four candidate axes before normalizing. Both signs of that control. Report the norm surviving and the maximum mean signed linear response change at each fixed radius under the clean-span constraint.",
    "next": "On new lists apply each fixed direction with opposite signs to the two vocabulary rows, at absolute 420 projection length and twice that length. Compare three protected edits against raw and controls on clamped and live core. Recover rows from a separate copy. Independently exchange the two natural projected lengths at first and last for matched middle strings on the same held-out lists. Use each recipient's own sign, retain both lengths, do not filter by magnitude or success.",
}


@lru_cache(maxsize=1)
def spec():
    old = prev.spec()
    return {
        "plan": lab_plan.digest(PLAN),
        "prior": old,
        "pairs": old["pairs"],
        "index": old["index"],
    }


def roles(i, job):
    check(i in INDICES and job in range(3), "calibration role")
    pos = -1 if i % 2 else 0
    words = prev.pairs()[(i // 8) * 96 + job : (i // 8 + 1) * 96 : 3]
    signs = [word[pos] == "B" for pair in words for word in pair]
    check(
        len(signs) == 64
        and all(x != y for x, y in zip(signs[::2], signs[1::2], strict=True)),
        "B/D pairs",
    )
    return signs


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
