"""Which of two context groups supports the flipped label and reverses it when restored?"""

import json

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import span_data as data
from experiments.cale import span_plan as p
from experiments.cale import span_report as report
from experiments.cale.causal_stats import check
from experiments.cale.tandem_report import WIN

PROTOCOL = {
    "status": "Secondary prediction made after inspecting 210, before any scored files from 211 were read. Only 211 can confirm it. Do not alter the main gates.",
    "contrast": "Same first two options as 210. In AB layout predict a larger effect of J on first-slot A to B, a larger effect of R on second-slot B to A. Test the two inequalities separately. Ordering of slots and original letter are confounded. Do not extrapolate to reversed letters or unseen prompt forms.",
    "backgrounds": "Compare measured live evaluations only. When D comes from AB compare AB + LJ and AB + LR. When D comes from BA compare BA with R restored to AB and BA with J restored to AB. These are direct measurements on the reciprocal rows. Keep each natural row at its recorded batch index. The prefix is identical. Exclude the fixed final-expert view because its reference changes on reversing the prompt.",
    "checks": "Require identical four logits for AB vs BA full restore, AB+D vs BA+LJR and AB+LD vs BA+JR and their reciprocals. Stop if any mismatch. Raw 23-state partition is L,J,D,R plus the unchanged prefix.",
    "tests": "For each slot and each D background require preferred context over rival on target vs strongest margin and unique target indicator. Require greater same-pair count of correct endpoints plus successful addition LX and reversal when restoring X alone on BA. Do not require L alone to retain AB for this count. Also report a strict subset requiring that. Compare all 384 pairs including ties and errors. Four positive 24-list means and a positive predeclared lower bound (same stratified 100000 draws, 0.025/1024). No reclassification of intermediate answers.",
    "limits": "Two intervals of unequal length. Not causal evidence for a specific token in R, a learned algorithm, per-coordinate superiority, or unique mediation. No claim about first-letter closure without further ablation.",
}


def reciprocal(z):
    original = z["base"]
    check(len(original) % 8 == 0, "incomplete batch")
    peer = np.arange(len(original)) ^ 1
    for left, right in (("base", "full"), ("d", "ljr"), ("ld", "jr")):
        check(np.array_equal(z[left], z[right][peer]), "reciprocal logits")
    return peer


def compare(z, ix, orig, goal, focal):
    check(len(ix) == 384 and focal in ("j", "r"), "panel")
    check(np.all(orig != goal), "no change")
    other = "r" if focal == "j" else "j"
    ix1 = ix ^ 1
    arms = {
        "AB": {"j": z["lj"][ix], "r": z["lr"][ix]},
        "BA": {"j": z["r"][ix1], "r": z["j"][ix1]},
    }
    terms = {}
    counts = {}
    for label, pair in arms.items():
        scores = {k: data.d.strength(v, goal) for k, v in pair.items()}
        counts[label] = {}
        for k, val in scores.items():
            wins = val["win"]
            counts[label][k] = {
                "target": int((wins == goal).sum()),
                "original": int((wins == orig).sum()),
                "tie": int((wins == 4).sum()),
                "margin": float(val["margin"].mean()),
            }
        for metric in ("choice", "margin"):
            terms[label + "." + metric] = scores[focal][metric] - scores[other][metric]
    native = (WIN(z["base"][ix]) == orig) & (WIN(z["base"][ix1]) == goal)
    stayed = WIN(z["l"][ix]) == orig
    exact = {}
    for cut in p.CUTS:
        add = WIN(z["l" + cut][ix]) == goal
        undo = WIN(z[cut][ix1]) == orig
        ok = native & add & undo
        counts[cut] = {
            "native": int(native.sum()),
            "added": int(add.sum()),
            "restored": int(undo.sum()),
            "both": int(ok.sum()),
            "both_and_l_stayed": int((ok & stayed).sum()),
        }
        exact[cut] = ok
    terms["paired"] = exact[focal].astype(float) - exact[other]
    tests = report.tests(terms)
    return {
        "preferred": focal,
        "n": len(ix),
        "counts": counts,
        "tests": tests,
        "pass": all(v["pass"] for v in tests.values()),
    }


def study(root, group):
    rows, values, refs = zip(
        *(data.half(root, seed) for seed in p.COHORTS[group]), strict=True
    )
    z = dict(zip(p.KEYS, np.concatenate(values, axis=1), strict=True))
    partner = reciprocal(z)
    rows = rows[0] + rows[1]
    letters = np.array([r["prompt_gold"] for r in rows])
    panels = {}
    for slot, cut in enumerate(("j", "r")):
        ix = np.array(
            [i for i, r in enumerate(rows) if r["slot"] == slot and r["mask"] % 2 == 0]
        )
        check(
            np.all(np.bincount(ix // 32) == 4)
            and np.all(letters[ix] == slot)
            and np.all(letters[partner[ix]] == 1 - slot),
            "pair",
        )
        panels[str(slot + 1)] = compare(z, ix, letters[ix], letters[partner[ix]], cut)
    return {
        "sources": lab_plan.digest(refs),
        "panels": panels,
        "pass": all(v["pass"] for v in panels.values()),
    }


def report_all(root=p.ROOT):
    check(
        preflight.read(root / "span-reciprocal-plan.json") == PROTOCOL,
        "secondary plan drift",
    )
    data.gate(root)
    return {
        "discovery": study(root, "210"),
        "test": study(root, "211"),
        "protocol": lab_plan.digest(PROTOCOL),
    }


if __name__ == "__main__":
    print(json.dumps(report_all(), indent=2, allow_nan=False))
