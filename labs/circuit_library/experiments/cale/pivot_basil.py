"""Hold treatment displacements fixed while replaying controls at new origins."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_thyme as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES, PANELS = old.ROOT, old.PRIOR, old.FRAMES, old.PANELS
SEED = 916549
LETTERS = "EFGHIJKLMNOPQRSTUVWXYZ"
PLAN = {
    "index": 549,
    "seed": SEED,
    "prior_protocol": lab_plan.digest(old.PLAN),
    "549": "Freeze the design, sites, axes, controls for the final layer, estimands, paired 10000 draws, gates, exact tests and thresholds of 545-548. Two fresh 96-stem panels per pair. Preserve disjoint unordered middle four, first five and complete six through 548. Disclose last five overlap. Place one non-ending A-D distractor in the middle, balanced within each 24. Use distinct unordered triples from E-Z in the middle. This is a transfer test to a changed population.",
    "550": "Repeat actual writes from 546 with all later computations live. At each intervention save the treatment displacement after rounding at its own origin. Sort by absolute treatment origin within each stream, rotate those displacements by +/-90 degrees and add at the recomputed control origins, then measure all realized geometries after rounding. No norm correction or dropping sites. Require the original gates for every relevant stage including both arms of a difference. The native clamps in cut are shared boundary conditions, not donor injections.",
    "551": "Predict positive early P and late T transfer to the opposite wording in AC last, both directions. Test 38 mediation by early minus cut. Test the early conditional effect with late donor increments fixed by all minus am. Under these contrasts require replication of a signed gap change on the corresponding isolated readout for a score claim. Do not claim additivity or necessity from a null result. Report BD and first separately.",
    "552": "Predict AC C to A last under report Answer will gain A-only wins on the PT readout for all five sites versus native, reverse on the return wording. Separate live, PT and joint. Repeat fixed-39-attention MLP checks from 548, including frozen competitor. Distinguish effects on gap, wins and alignment. No comparison to 545 as a randomized arm. No post-hoc changes to eligibility, denominators or error budget.",
}


def history():
    five, six, middle = old.history()
    for a, b in old.pairs():
        five.update(frozenset(x) for x in (a[:5], a[1:], b[1:]))
        six.update(map(frozenset, (a, b)))
        middle.add(frozenset(a[1:5]))
    return five, six, middle


@lru_cache(maxsize=1)
def pairs():
    five, six, middle = history()
    pool = list(itertools.combinations(LETTERS, 3))
    rng = random.Random(SEED)
    rng.shuffle(pool)
    rows = []
    for k in range(384):
        label = PANELS[k % 4][:2]
        distractor = ("BD" if label == "AC" else "AC")[k // 4 % 2]
        for i, triple in enumerate(pool):
            seq = (*triple, distractor)
            m = frozenset(seq)
            if m in middle:
                continue
            for first in rng.sample(LETTERS, len(LETTERS)):
                prefix = m | {first}
                full = {prefix | {c} for c in label}
                if first in m or prefix in five or not full.isdisjoint(six):
                    continue
                stem = first + "".join(rng.sample(seq, 4))
                rows.append([stem + c for c in rng.sample(label, 2)])
                five.add(prefix)
                six.update(full)
                pool.pop(i)
                break
            else:
                continue
            break
        check(len(rows) == k + 1, "unused triples")
    return [pair for j in range(4) for pair in rows[j::4]]


@lru_cache(maxsize=1)
def spec():
    ref = old.spec()
    check(
        ref == json.loads((ROOT / "pivot-thyme-inputs.json").read_bytes()),
        "545 reference",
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
