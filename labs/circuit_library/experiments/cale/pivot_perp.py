"""Sensitivity on the same 391 lists using new local controls, never new subjects."""

import json

from experiments.cale import lab_plan
from experiments.cale import pivot_bilinear as prev

ROOT = prev.ROOT
KEYS = (
    "insert.gate",
    "insert.up",
    "insert.both",
    "repair.gate",
    "repair.up",
    "repair.both",
    "linear",
    "peer",
)
SHIFTS = (1, 2, 4, 8, 16, 32)
SIGNS = ("positive", "negative")
PLAN = {
    "prior": prev.spec(),
    "keys": KEYS,
    "masks": SHIFTS,
    "signs": SIGNS,
    "reuse": "Repeat all 391 contexts. Retain the failed signed reflections and the 391 verdict in the record. Change only the layer 39 shared-output controls for head 5 and direct linear/peer edits. Preserve all 389-style source controls and all non-mirror contrasts. Require identical native, upstream and downstream scores for every unchanged arm. Sensitivity only. Do not count this as an independent replication.",
    "local": "Sort recipient coordinates stably by absolute magnitude to pair similar BF16 spacings. For each mask pair index k with k xor mask in sorted order and rotate the displacement 90 and -90 degrees. Restore coordinate order. For each row use the mask with lowest worst absolute cosine or relative length error over both rounded directions, ties by mask order. No model prediction enters the selection. Require identical zero rows and absolute cosine and relative length error <=.03 for every other row in both directions. Check the two controls against the same original row.",
    "tests": "Reuse 391 eligibility, source, complement, transfer and product criteria. Replace the old mirror comparison by both rotated controls. Require each predicted gate/up/joint insert and repair effect, and each linear and peer direct effect, to beat both controls on requested lead and J minus partner. Also require each adjusted last minus first J-minus-partner effect. Keep every other score and cue comparison. Keep strict correctness as a separate result. Report all 391 and new tests against a combined family of 4096. Do not rescue any failed native or transfer criterion. Require all four last cells.",
}


def spec():
    return {"plan": lab_plan.digest(PLAN), "index": prev.spec()["index"]}


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
