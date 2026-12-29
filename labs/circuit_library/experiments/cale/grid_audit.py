"""Verify the immutable data, cross-validate all winners, and count independent lists."""

import json
from pathlib import Path

from experiments.cale import lab_plan, preflight
from experiments.cale import suffix_audit as previous
from experiments.cale.causal_stats import check

CURRENT = (
    "gridfit",
    "crosscue",
    "cuecheck",
    "rankpart",
    "rankagain",
    "polarity",
    "polarcheck",
)


def history():
    role = previous.role
    route = role.route_audit
    seen = set()
    for k in (
        *route.earlier.PREVIOUS,
        *route.earlier.CURRENT,
        *route.CURRENT,
        *role.CURRENT,
        *previous.CURRENT,
    ):
        groups = {tuple(sorted(r["list"])) for r in previous.experiment(k).rows()}
        check(
            len(groups) == (192 if k == "anchors" else 48) and not seen & groups,
            "history",
        )
        seen.update(groups)
    check(len(seen) == 2784, "incomplete history")
    return seen


def verify_positions(data, positions):
    for name, arms in data.items():
        receiver, e, s = name.split("_")
        j = ("R1", "R4", "L1", "L4").index(receiver)
        for k, counts in arms.items():
            check(counts == positions[k][int(e)][int(s)][j], "position mismatch")


def verify_effects(rows, scores, rec, key):
    """Recompute every displayed interval center without the reshape/sign code."""
    for i, ending in enumerate(("find", "choose")):
        for s, direction in enumerate(("add", "subtract")):
            group = [r for r in rows if r["style"] == 2 * i and r["suffix"] == s]
            for j, receiver in enumerate(("R1", "R4", "L1", "L4")):
                prompts = [
                    r
                    for r in group
                    if ("L" if r["left"] else "R") + str(r["k"]) == receiver
                ]
                check(len(prompts) == 48, "missing recipient")

                def gap(arm, prompts=prompts):
                    total = 0.0
                    for r in prompts:
                        z = scores[arm][r["id"]]
                        a, b = (r["options"].index(r["list"][pos]) for pos in (-1, 0))
                        total += z[a] - z[b]
                    return total / len(prompts)

                expected = {}
                cell = ending + "_" + direction
                if key in ("crosscue", "cuecheck"):
                    for donor, v in rec["donors"].items():
                        for scale in ("raw", "equal"):
                            x = v["cells"][cell + "_" + scale]["responses"][receiver]
                            expected[scale + "_" + donor] = (1 - 2 * s) * x["physical"][
                                "ci"
                            ][1]
                elif key in ("rankpart", "rankagain"):
                    for arm, c in rec["cells"][cell]["physical"].items():
                        expected[arm] = (1 - 2 * s) * c[j]["ci"][1]
                elif key in ("polarity", "polarcheck"):
                    for arm, c in rec["cells"][ending]["changes"].items():
                        expected[arm] = (-1 if arm == "minus" else 1) * c[s][j]["ci"][1]
                check(
                    expected
                    and all(
                        abs(gap(k) - gap("base") - v) < 1e-9
                        for k, v in expected.items()
                    ),
                    "incorrect signed change",
                )


def audit(root, keys=CURRENT):
    seen = history()
    total = 0
    result = {}
    for index, k in enumerate(keys, 91):
        module = previous.experiment(k)
        check(module.NAME == f"{k}-{index}", "trial id")
        rows = module.rows()
        previous.check_rows(rows, k)
        groups = {tuple(sorted(r["list"])) for r in rows}
        check(len(groups) == 48 and not seen & groups, "reused list")
        seen.update(groups)
        path = root / module.NAME
        rec = previous.experiment(k + "_report").report(path)
        check(rec == preflight.read(path / "report.json"), "different report")
        if module.ARMS:
            _, scores = previous.gate.read_trials(path, module, rec["rules"])
            verify_positions(previous.counts(rows, scores, k), rec["positions"])
            verify_effects(rows, scores, rec, k)
        total += len(rows) * len(module.ARMS)
        result[module.NAME] = {
            "rows": len(rows),
            "arms": len(module.ARMS),
            "lists": lab_plan.digest(sorted(groups)),
            "report": lab_plan.digest(rec),
            "worst_control": rec.get("worst"),
        }
    return {"disjoint_since_36": len(seen), "score_vectors": total, "trials": result}


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent), indent=2))
