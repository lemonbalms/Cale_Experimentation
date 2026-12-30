"""Replay the 418/419 subjects to fit readouts using only the calibration population."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_iris as archive

r = archive.prev
ROOT, PRIOR, PANELS, FRAMES = r.ROOT, r.PRIOR, r.PANELS, r.FRAMES
NATIVE, FULL = r.NATIVE, r.FULL
ARMS = (NATIVE, FULL, "core")
STATES = ("clean", "live", "held")
IDS = tuple(ord(c) - 33 for s in PANELS for c in s)
RADIUS = 0.28009662579727285
METHODS = {"mean": None, "ridge": 0.25, "tight": 0.025}
HASHES = (
    (
        "2e17ef58461178694d90a094eab5b68aa4581728091bf7d753fdabd048d614d6",
        "064da781b169a4cc4454c5cd26a05f4d6d148caa9793b51ffcdcb5c9ff6690b4",
        "e8a99f1df2827334b815ee08292720fa2e5e7eaa49bbd5b442d3f83a5bea3498",
    ),
    (
        "606c47f2fba09999e09c29e4a991cb81c4a45b448221a8fed639dce1c9993fb3",
        "523c444950b38228727a645734fe081268f9ee0b75b4b92b7d0ffe8313f6929c",
        "78b04365b91b521696a02db0201e4745ee9eb97c89d84ef182332f2c5d7d46f7",
    ),
)
PLAN = {
    "version": 426,
    "pairs": PANELS,
    "frames": FRAMES,
    "source": HASHES,
    "methods": METHODS,
    "r": RADIUS,
    "archive": "Recompute all 4608 synthetic 418/419 questions. Require identical token, checkpoint, alphabet logits and top two for native, full peer, core and held core. Save clean mixer outputs as little endian BF16 for covariance replay, oriented live and held sums by last-letter frame and checksums only for the six actual vocabulary rows. No selected subset.",
    "fit": "C contains every 2048-wide clean state. Remove 48 means by frame and ending (including first controls). For each letter pair form oriented mean clean minus core on ending questions, equally weighting live and held. In the complement of the means choose (a) normalized projection or (b) normalized inverse second moment times projection, adding 0.25 or 0.025 times identity. Solve on the projected inputs. Adjacent coordinate rotations projected off all means and treatment directions with both signs. Freeze all three before independent testing.",
    "test": "Compare one and two radii, own two rows, four unrelated rows, and all six together on unseen subjects. Opposed edits. Require actual BF16 controls, full-vocabulary decisions, no other row effect and exact undo. Evaluate the original 425 choice and strong score criteria per pair, path and dose. Do not tune on the new sample.",
}
pairs = r.pairs


@lru_cache(maxsize=1)
def spec():
    a = archive.spec()
    return {
        "plan": lab_plan.digest(PLAN),
        "prior": a,
        "index": a["index"],
        "pairs": a["pairs"],
    }


def signs(i, job):
    k = i // 8
    group = pairs()[k * 96 + job : (k + 1) * 96 : 3]
    return [1 if x[-1] == PANELS[k][0] else -1 for pair in group for x in pair]


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
