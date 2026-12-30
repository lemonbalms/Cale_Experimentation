"""Freeze a common input direction for independent MLP38 row interventions."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_hazel as old

fit, ROOT, PRIOR, FRAMES = old.fit, old.ROOT, old.PRIOR, old.FRAMES
PANELS, GROUPS, NATIVE, FULL, ARMS, SOURCES = (
    old.PANELS,
    old.GROUPS,
    old.NATIVE,
    old.FULL,
    old.ARMS,
    old.SOURCES,
)
pairs = old.pairs
SCAN = old.old.SCAN
TARGET = 404
CALIBRATION = "2ea77bbbfb64cc4622ecedfe07b7de11a45ac51614b7af799ae212fcf560ef58"
PLAN = {
    "version": 440,
    "panels": PANELS,
    "frames": FRAMES,
    "target": TARGET,
    "scan": SCAN,
    "archive": CALIBRATION,
    "sample": "Replay 437 exactly. Use only the 768 natural-swap AC last prompts (both A and C, four wordings). At the last token store native and changed inputs to the shared MLP38, raw gate and up responses, post-SiLU and product 404. Verify all baseline arms and the frozen products against 437.",
    "estimator": "Let X be all native rows, D all changed minus native inputs, Z the changes of gate and up before SiLU. Mean D from C endings minus mean D from A endings, divided by two, is u. Compare simple direction u to its component orthogonal to the span of X. For each direction v choose two fixed row increments with least squares slope -(Dv)' Z / ||Dv||^2 times v. No intercept. For the protected vector include opposite signed controls of equal norm using a 90 degree coordinate-pair rotation projected off X and u. Record norm, subspace residual and in-sample errors. No tests here.",
    "next": "Before new data freeze hashes. On new 96 backgrounds intervene on each actual input row separately and together, restore, compare null controls, zero row equivalence and held vs live 39. Separate the channel from its other seven, and vary attention and MLP paths controlling the original score margin.",
}


@lru_cache(maxsize=1)
def spec():
    prior = old.spec()
    return {
        "prior": prior,
        "index": prior["index"],
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
