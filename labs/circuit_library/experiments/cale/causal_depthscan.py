"""Test at what depths the same two lines can independently change the answer."""

from experiments.cale import causal_partition as previous
from experiments.cale import lab_plan, preflight

NAME = "depthscan-55"
SEED = 280097
weight = previous.weight
project = previous.project
LAYERS = (7, 11, 15, 19, 23, 27, 31)
SITES = ("list", "choices")
ARMS = (
    "base",
    "noop",
    *(f"{s}_{i}_{k}" for i in LAYERS for s in SITES for k in ("send", "ctrl")),
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "arms": list(ARMS),
    "design": "48 further independent lists, right first, same exact prompt pairs, endings and token partitions as partition-53. After each of seven layer outputs, swap just the entire list line or just the displayed choices line (identical token IDs). Each branch gets one intervention at one depth. Control at same site cyclic shift by 257 flattened coordinates on delta with norm check <3%. Interleave clean and edited branches through the final layer.",
    "test": "Require positive baseline omission gain in target minus opposite and strict accuracy with paired 95% bounds. For each site and depth require positive signed exchange gain over zero and absolute matched perturbation in both directions and both endings. For depth search use two-sided 95% Bonferroni family over 14 candidates (10000 paired stratified bootstrap means as recenter-45, both panel means positive). Also show unadjusted L19 as direct replication. Report simultaneous strict switches vs controls and intersections. Descriptive adjacent contrasts. First detected does not mean origin. A difference in significance is not evidence of transfer between regions.",
}


def rows():
    data = previous.rows(SEED)
    for r in data:
        r["id"] = r["id"].replace("partition-", "depthscan-")
    return data


def contract():
    data = rows()
    return RULES | {
        "rows": lab_plan.digest([data, [project.fit.factor.render(r) for r in data]])
    }
