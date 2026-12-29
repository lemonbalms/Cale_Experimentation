"""Digests fixed before evaluating either input group."""

from experiments.cale import binding_plan as p
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

SIGNED = {
    280206: "340f53d1b5a887e1c9443d7e21c0e5a51aea1910265fac177350c87d76cf2cf2",
    280207: "da550c16bdf96d5a676e4ba5b456cbd9a9e725aa066e3ff27055f58c75ede6f8",
}


def verify(folder):
    rules = preflight.read(folder / "rules.json")
    seed = rules["seed"]
    check(
        folder.name == p.SEEDS[seed]
        and rules == p.contract(seed)
        and lab_plan.digest(rules) == SIGNED[seed],
        "sealed conditions",
    )
    return seed
