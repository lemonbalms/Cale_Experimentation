"""Preregister readout transport and direction exchange on independent stems."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_pear as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES = old.ROOT, old.PRIOR, old.FRAMES
PANELS, NULLS, MASKS = old.PANELS, old.NULLS, (0, 13)
ARMS, FULL, NATIVE = old.ARMS, old.FULL, old.NATIVE

SEED = 1291167
FAMILY = 262144
METRICS, CHANNELS = old.METRICS, old.CHANNELS
EDITS = ("raw", "static", "gate", "local", "foreign")
STAGES = ("frozen", "live", "update")
BASES = ("original", *EDITS)
DIRECT = {f"{a}_{s}": a + "_source" for a in BASES for s in STAGES[:2]}
PAIRS = (
    ("raw", "static"),
    ("static", "local"),
    ("raw", "gate"),
    ("gate", "local"),
    ("foreign", "local"),
)
CHANGES = (*(("original", x) for x in EDITS), *PAIRS)
TESTS = tuple(
    f"{name}_{s}"
    for name in (*BASES, *(a + "_vs_" + b for a, b in CHANGES))
    for s in STAGES
)
PLAN = {
    "index": 509,
    "seed": SEED,
    "family": FAMILY,
    "panels": PANELS,
    "frames": FRAMES,
    "metrics": METRICS,
    "channels": CHANNELS,
    "masks": MASKS,
    "direct": DIRECT,
    "changes": CHANGES,
    "tests": TESTS,
    "509": "Four 96-stem panels as in 505 with history extended through 508. No screening. Test 129 and 116 on all prompts. Interchange incoming streams 0,2,3 of the final token of layer 39 with its peer keeping host attention. Restore only the selected shared scalar product from this switch to host on the host background. Require unchanged source under undo through logits and full block on zeroing its output column.",
    "510": "Predict frozen C-A (129) or D-B (116) response by multiplying the scalar change, shared gate, and inner product of the column with the LM row difference weighted by the four-stream mean of N*R*G. N=1+trained normalization weight, R=write gain times inverse RMS, G=final gate. Fix factors at each arm's own switched source. Cross-check by FP64 forward evaluation of the ideal change. For original and raw cut allocate the predicted change above the scalar-only model by averaging the six orders of introducing N,R,G. Absent factors are one for N and within-example means for R and G. Diagnostic only. For each raw-cut ending and panel pool four last wordings. Predict 116 residual with relative RMS error <=.20 and sign match >=.85 including ties as a separate sign, nonzero observed power required. Report 129 identically.",
    "511": "Remove one component from a detached BF16 output column along the raw LM contrast, contrast times stream-mean N, contrast times stream-mean G, full transported direction, or full direction of next stem cyclically within worker at same ending and wording. Directions computed once at unedited switch and held for both endpoints. Compare each loss with opposite orthogonal weight displacements and compare pairs of edits with differences of corresponding weight controls. Require projection residual, length error and absolute control cosine <=.05 per worker and ending grouped by squared norm. Check undo. Hypothesis static improves on raw and local improves on static. Alternatives include common gate and rounding. Require direct local vs foreign evidence before assigning prompt specificity.",
    "512": "Per arm measure frozen mixer (source RMS and gate), live and live minus frozen. Compare each against both absolute residual rotation controls using same source and mixer procedure, subtract paired controls before magnitude. Weight comparisons use their own starts and respective absolute weight controls. Use 505 eligibility, grouped residual geometry, metrics and correction. Exact one-sided sign tests against zero and both absolute controls, both signs, positive balance in all four blocks of 24 and p<.025/262144 in each of four wordings and both panels. 32 frames x 2 endings x 2 channels x 48 contrasts x 5 metrics x 6 tails = 184320. Bootstrap 10000 draws clustered by stem across wordings. Require both margins for robust margin claims. Non-replication cannot demonstrate equivalence.",
}


def columns(i):
    return [v[0] for v in CHANNELS.values()]


def history():
    five, six, middle = old.history()
    for a, b in old.pairs():
        check(
            frozenset(a[:5]) not in five and frozenset(a[1:5]) not in middle,
            "505 overlap",
        )
        five.update(frozenset(x) for x in (a[:5], a[1:], b[1:]))
        six.update(map(frozenset, (a, b)))
        middle.add(frozenset(a[1:5]))
    return five, six, middle


@lru_cache(maxsize=1)
def pairs():
    five, six, middle = history()
    pool = list(itertools.combinations("EFGHIJKLMNOPQRSTUVWXYZ", 4))
    rng = random.Random(SEED)
    rng.shuffle(pool)
    rows = []
    for k in range(384):
        label = PANELS[k % 4][:2]
        while pool:
            seq = pool.pop()
            m = frozenset(seq)
            if m in middle:
                continue
            letters = "EFGHIJKLMNOPQRSTUVWXYZ"
            for first in rng.sample(letters, len(letters)):
                prefix = m | {first}
                full = {prefix | {c} for c in label}
                if first in m or prefix in five or not full.isdisjoint(six):
                    continue
                stem = first + "".join(rng.sample(seq, 4))
                rows.append([stem + c for c in rng.sample(label, 2)])
                five.add(prefix)
                six.update(full)
                break
            else:
                continue
            break
        check(len(rows) == k + 1, "unused lists")
    return [pair for j in range(4) for pair in rows[j::4]]


@lru_cache(maxsize=1)
def spec():
    ref = old.spec()
    check(
        ref == json.loads((ROOT / "pivot-pear-inputs.json").read_bytes()),
        "505 reference",
    )
    return {
        "index": ref["index"],
        "block": 0,
        "previous": lab_plan.digest(ref),
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
