"""Digests fixed before evaluating either input group."""

from experiments.cale import injection_plan as p
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

SIGNED = {
    280208: "814ef0638ba85e475010cbc86e4f65105150a678ea4f3fc69ec59ea11b450979",
    280209: "d92ea6d63359082e9755ada92ac4b6e7879355dc6134ce5448bc19f6abc0d0cb",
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
