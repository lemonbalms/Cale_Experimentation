"""Preregister crossed wording sources and direct residual contributions by layer."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_walnut as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES = old.ROOT, old.PRIOR, old.FRAMES
PANELS, NULLS, MASKS = old.PANELS, old.NULLS, old.MASKS
ARMS, FULL, NATIVE = old.ARMS, old.FULL, old.NATIVE
SEED = 917541
# The four wordings use bits 2 (copy/report) and 1 (Reply/Answer).
WORDS = ("copy Reply", "copy Answer", "report Reply", "report Answer")
GRID = tuple("".join(map(str, z)) for z in itertools.product(range(4), repeat=3))
ROLES = ("host", "P", "T", "fixed", "all", "background", "absolute")
CHANGES = (1, 2, 3)
TRACED = (0, 3)
STEPS = (
    *(f"{layer}{s}" for layer in range(39) for s in ("a", "m")),
    "round",
    "39a",
    "39m",
)
DEPTH = ("single", "prefix")
AXES = ("unique02", "unique3")
STATES = ("host", "P", "PT")
METRICS = ("strict", "margin", "peer", "gap")
VARIANTS = ("actual", *NULLS)
FAMILY = 524288
BASE = len(ROLES) * len(CHANGES) + len(AXES) * (2 * len(STATES) - 1)
TAILS = (32 * BASE + 16 * len(STEPS) * len(DEPTH)) * 2 * len(METRICS) * 6
PLAN = {
    "index": 541,
    "seed": SEED,
    "frames": FRAMES,
    "panels": PANELS,
    "masks": MASKS,
    "words": WORDS,
    "grid": GRID,
    "roles": ROLES,
    "changes": CHANGES,
    "traced": TRACED,
    "sites": STEPS,
    "depth": DEPTH,
    "axes": AXES,
    "states": STATES,
    "metrics": METRICS,
    "family": FAMILY,
    "tails": TAILS,
    "541": "Fresh pairs disjoint from prior first five, middle four and full six through 540. Record final five overlap. Preserve both cues and endings. Cross host, paired 02 projection P and stream 3 difference T for all 4x4x4 wordings, using the frozen 414 axes. Add P and T differences to the host before layer 39 and keep host attention and MLP write. Reproduce local skip and other corners. Predict a larger C minus A score and fewer strict A wins on report Answer than copy Reply. No selection on winners.",
    "542": "For each recipient h and alternate g differing in one or both wording bits, move one role from hhh at a time, all from hhh, and host from h33 to g33. Also fix the absolute shifted 023 from wording 3 and exchange only the remaining background (1 and final writes), or only shifted 023 while keeping other terms at h. Predict host dominance over the T effect on C to A. Assess replication for each oriented contrast in both independent panels. Report all four metrics, top identities, and first control. Same changes in reverse required for wording attribution. Two signed, magnitude-ordered quarter turns within streams on the realized final residual change, same origin. Compare magnitude of separate roles descriptively.",
    "543": "Deep contrast 0 vs 3 both directions for each cue and stem with P and T fixed to wording 3. Trace last token after each attention and whole post-attention branch at layers 0-38 and after 39 attention and write, separating the rounding bridge where P and T are added. Change terminal residual by each single net write difference, also by every cumulative difference, holding other writes fixed. Restore and require complete terminal and full-vocabulary endpoints. Predict a reproducible positive host C-A displacement. Report earliest significant and first sustained (all remaining prefixes) separately. Require both orientations, both panels and matched controls. These are controlled direct paths. No claim of earliest upstream computation or downstream rerouting.",
    "544": "At the actual output pair orthogonalize each 533 and 540 predicted direction against the other and remove its projection from the row difference. Test two rotated edits, original winner preservation across all inputs, paired attenuation on P and PT and net of host. Log retained coefficient drift after rounding. Require exact disk restoration of rows and all logits. 537 native eligibility. Compare every effect to zero and both absolute rotation effects per ending, exact one-sided paired p<.025/524288 for both signs, positive votes per consecutive 24 stems, both panels for each wording. Match doses within 5 percent and absolute cosine <=.05 per worker and ending total and each nonzero stream. Joint zero stream permitted, not a zero total. A general role needs every applicable wording context. Preserve paired stems in 10000 bootstrap draws.",
}


def history():
    five, six, middle = old.history()
    for a, b in old.pairs():
        check(
            frozenset(a[:5]) not in five and frozenset(a[1:5]) not in middle,
            "537 overlap",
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
        ref == json.loads((ROOT / "pivot-walnut-inputs.json").read_bytes()),
        "537 reference",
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
