"""Stem-matched measurements and preselected native failures with dose controls."""

import json

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_screen as screen
from experiments.cale.causal_stats import check

ROOT = screen.ROOT
LAYERS = tuple(range(34, 40))
PAIRS = {"target": [18, 19], "control": [28, 29]}
ARMS = (
    "clean",
    "edit",
    "control",
    "fixed",
    "control.fixed",
    "no_shared",
    *("drop" + str(i) for i in LAYERS),
    "free",
    "control.free",
    "repair",
    "undo",
)
I = {k: i for i, k in enumerate(ARMS)}
FAMILY = screen.FAMILY
GROUPS = {"paired": ("368", "369"), "challenge": ("370", "371")}
PLAN = {
    "previous": screen.frozen(),
    "layers": LAYERS,
    "groups": GROUPS,
    "arms": ARMS,
    "heads": PAIRS,
    "family": FAMILY,
    "paired": "Two cohorts of 96 new four-letter stems. Each stem takes the same cyclic donor rule on four disjoint quartets. Rotate by one in the presampled random order (one donor per recipient). Use mean over the quartet as one observation. Test paired contrasts across ending sets on the same stem and keep each set separate.",
    "challenge": "Take the predeclared 96 lowest native leads per split after selecting one permutation per stem. Ordered quartet A,D,B,C. Rotate +1,+2,+3. Never treat these as independent. Natural row for inclusion and rebatched clean result for stable-error checks. Count all losses and recoveries. Never select a new case after seeing an intervention.",
    "intervention": "For each token batch use a single original prefix computation through layer 33. At the last token before layer 34 output projection place equal recipient-donor means at heads 18+19. For a matched control scale the displacement at the output of 28+29 to match the target projection displacement to 3% relative L2 after BF16 rounding. Check every donor, no selection by score. Keep live MLP but freeze attention writes from 35 through 39 at the actual clean value except on free arms. For fixed arms freeze MLP writes at 34 through 39 too. For no_shared and drop34..39 clamp just the shared expert output vector before its sigmoid multiplication at every or a single indicated layer. All routed experts and gains remain adaptive unless the entire write is fixed. Independently restore checkpoint columns, restore the shared output from a live calculation after clamping a copy, and cancel the edit. Require exact restoration at all layers.",
    "outcome": "For paired stems subtract clean from the chosen rival logit less the mean of the other two rivals. Repeat for unique wins in units of 1/8 within each quartet. Test edit, fixed, free vs zero and vs matched control. Compare edit minus fixed amplification for each group and paired differences of JKLM, QRST, WXYZ and their mean against ABCD. For raw and matched contrasts require all four differences. Test contribution of shared vector with all other computations adaptive, both signs of edit minus no_shared and edit minus each omission per ending group and averaged over groups. Report average influence separately from universal influence. An omission is not evidence for layer sufficiency or storage. Do not generalize a shared-vector effect to control heads.",
    "inference": "Preserve all 96 units per paired cohort with fixed index blocks of 24. Each direction must pass four positive block means and both 1.2M stratified resamples or exact integer resampling at .025/512 one-sided. Replicate in both. Gate on at least 80/96 native and clean successes per recipient slot and ending group with >=17/24 and positive average gap per block. Keep negative controls and every wrong answer. Report ties, native score drift and edit-induced changes independently.",
    "errors": "Among assigned A items stable errors require the same strictly wrong top ID on screening, the new native call and every clean batch. Strictly correct at all baselines defines stable positives. Others are unstable. Test a unique A win in all three rotations on stable errors, paired against matched control by exact one-sided signs for edit and free, requiring both cohorts at .025/512. Also compare on initially correct A and report all harms in every role. On the stable errors report paired loss of three-way rescue upon each omission and all-shared clamp, without making layer necessity claims unless replicated against the unaltered edit. Report correct versus strongest other margins and correct versus original wrong letter where available. A repeated wrong-to-right outcome is a case, not an independent mechanism.",
}


def select(summary):
    out = []
    for label in ("A", "B"):
        panel = summary["cohorts"][label]["cases"]
        check(
            len(panel) == 96 and len({frozenset(r["word"][:4]) for r in panel}) == 96,
            "cases",
        )
        out.append([[r["word"][:4] + c for c in "ADBC"] for r in panel])
    return out


def groups(key, summary):
    if key == "paired":
        return [
            [four for block in panel for four in block] for panel in screen.panels()[0]
        ]
    check(key == "challenge", "study")
    return select(summary)


def manifest(key, summary):
    panels = groups(key, summary)
    check(
        all(len(panel) == (384 if key == "paired" else 96) for panel in panels), "size"
    )
    return {
        "plan": lab_plan.digest(PLAN),
        "selection": lab_plan.digest(summary),
        "study": key,
        "panels": lab_plan.digest(panels),
        "index": summary["index"],
    }


def references(root=ROOT):
    summary = preflight.read(root / "pivot-screen.json")
    check(summary["input"] == screen.frozen(), "screen")
    return summary


if __name__ == "__main__":
    print(json.dumps({"plan": lab_plan.digest(PLAN)}, indent=2))
