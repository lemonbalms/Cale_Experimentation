"""Exploratory paired counts, independent of the registered interaction tests."""

import json

from experiments.cale import pivot_fork as f
from experiments.cale import pivot_value_view as view
from experiments.cale import preflight
from experiments.cale.causal_stats import check


def classify(arms, trial):
    """Include every list, even when it was incorrect before intervention."""
    lookup = dict(zip(arms, trial, strict=True))

    def native(k):
        return lookup[k][1] > 0

    if not native("clean"):
        return "wrong_original"
    if not all(
        native(f"{mode}.two.{op}") for mode in f.MODE for op in ("move", "rotate")
    ):
        return "control_changed"
    opposite = [lookup[f"{mode}.two.swap"][2] > 0 for mode in f.MODE]
    if all(opposite):
        return (
            "back"
            if all(native(mode + ".both.swap") for mode in f.MODE)
            else "switched"
        )
    if any(opposite):
        return "one_mode"
    if all(native(mode + ".two.swap") for mode in f.MODE):
        return "stable"
    return "other"


def alternative_rules(words, trials, t):
    """Post hoc comparison only. Never changes the gate or the declared target."""
    observed = [
        (w, r[f.I["clean"]][0], (min, max)[t](w))
        for w, r in zip(words, trials, strict=True)
    ]
    different = [(w[3 * t], z, alpha) for w, z, alpha in observed if w[3 * t] != alpha]
    return {
        "alphabetic": sum(z == alpha for w, z, alpha in observed),
        "disagree": len(different),
        "position_only": sum(z == original for original, z, alpha in different),
        "alphabetic_only": sum(z == alpha for original, z, alpha in different),
        "absent_A": sum(z == "A" and z not in w for w, z, alpha in observed),
    }


def describe(panel, reference):
    results = {}
    success = []
    for l in "AB":
        for t, trials in enumerate(panel["trials"][l]):
            groups = {
                k: []
                for k in (
                    "wrong_original",
                    "control_changed",
                    "one_mode",
                    "stable",
                    "other",
                    "switched",
                    "back",
                )
            }
            for n, trial in enumerate(trials):
                groups[classify(panel["arms"], trial)].append(n + 1)
            selected = sorted(groups["switched"] + groups["back"])
            check(
                len(trials) == 96
                and [i - 1 for i in selected] == reference[l][t]["shared"],
                "paired mismatch",
            )
            success.append(set(selected))
            results[l + str(t)] = {k: len(v) for k, v in groups.items()} | {
                "original_diagnostic": alternative_rules(panel["words"], trials, t),
                "transfers": selected,
                "returns": groups["back"],
            }
    results["both_prompts"] = [sorted(success[t] & success[2 + t]) for t in range(2)]
    results["both_directions"] = [sorted(success[t] & success[t + 1]) for t in (0, 2)]
    results["all_four"] = sorted(set.intersection(*success))
    return results


def main(key, root=view.ROOT):
    panels = view.scores(f.Study(key), root)
    report = preflight.read(root / f"pivot-{key}.json")
    return {g: describe(b, report["cohorts"][g]["paired"]) for g, b in panels.items()}


if __name__ == "__main__":
    print(json.dumps({k: main(k) for k in f.GROUPS}, indent=2))
