"""Discovery only: separate residual, attention and MoE routes to the choice line."""

from experiments.cale import causal_partition as previous
from experiments.cale import lab_plan, preflight

NAME = "conduit-57"
SEED = 280099
weight = previous.weight
project = previous.project
KINDS = ("attn", "moe", "state")
CELLS = tuple(f"{s}{i}" for i in range(20, 24) for s in KINDS)
REFERENCE = ("base", "noop", "send", "rotated", "relay", "drop", "restore", "ctrl")
ARMS = (*REFERENCE, *(f"{op}_{s}" for s in CELLS for op in ("put", "hold")))
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "heads": weight.LOCK,
    "arms": list(ARMS),
    "design": "Discovery only, 48 new lists, natural matched omission as linepath-56. L19 swap source line. At L20-23 on displayed choices isolate whole post-layer residual, attention output or combined MoE output before residual injection. Send only that component into clean, or clamp only that component to clean in swap. At L23 propagate ONLY the resulting choice line on a clean background in both cases. Keep raw swap, relay, drop, rotation and exact restoration references.",
    "selection": "For each component minimum over four cells (two endings, two transfer directions) of BOTH mean put-minus-base and relay-minus-hold (signed target over mirror). Rank within attention and MoE separately descending, tie by earlier layer. Freeze first and runner-up of each for fresh verification. Negative scores still get recorded. Residuals are references, L23 residual is an identity. No selection by correctness or evidence claim on these data.",
}


def fresh(seed, name):
    data = previous.rows(seed)
    for r in data:
        r["id"] = r["id"].replace("partition-", name + "-")
    return data


def rows():
    return fresh(SEED, "conduit")


def seal(data, rules):
    return rules | {
        "rows": lab_plan.digest([data, [project.fit.factor.render(r) for r in data]])
    }


def contract():
    return seal(rows(), RULES)
