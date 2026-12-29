"""260. Sensitivity to batching on the same 192 Korean lists, never independent evidence."""

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_path as study
from experiments.cale.causal_stats import check

ROOT = study.ROOT
TAGS = ("clean", "prefix", "rot+", "rot-", "undo", "post19", "post23", "post27")
CUTS = (19, 23, 27)
PLAN = {
    "study": 260,
    "prior": lab_plan.digest(study.RULES),
    "previous": preflight.read(ROOT / "pivot-path.json")["hashes"],
    "arms": TAGS,
    "cuts": CUTS,
    "check": "Same 192 lists. A single joint 16-row forward per list with no padding or unrelated prompts. Eight identical copies of each Korean pair through exit 15. Swap and undo before continuing. Assert exact identity to clean at every layer of the undo branch, and to prefix through each cut. Same prompt IDs in every arm.",
    "scope": "Post-hoc sensitivity only after 259. Refer to the original native gate, report every miss and recheck the native threshold on the within-batch clean row in both directions. Do not change the verdict for 259. The number of experts receiving each token may differ across arms but all share the same grouped invocation.",
    "readout": "Apply the 259 source criteria against joint clean and the two joint rotations. Additionally test delayed removal of every pre-item change at exits 19, 23 and 27 against the same controls. Use both directions, four strata, corrected limits, fixed 0.025/256 across both panels. All 3 cutoffs are exploratory. No claim of specific attention mediation or independent reproduction.",
}


def terms(x):
    terms = {}
    for name in ("prefix", "post19", "post23", "post27"):
        for t in (0, 1):
            for m, field in (("wins", "other"), ("margin", "target_gap")):
                value = x[name][field][:, t]
                terms[f"{name}.abs.{t}.{m}"] = (value, 0.5 if m == "wins" else 0)
                for other in ("clean", "rot+", "rot-"):
                    terms[f"{name}.{other}.{t}.{m}"] = (
                        value - x[other][field][:, t],
                        0,
                    )
    check(len(terms) == 64, "tests")
    return terms
