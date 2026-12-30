"""Lock a one-dimensional interchange and a source-independent reader test."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_chord as chord
from experiments.cale import pivot_hinge as hinge
from experiments.cale import pivot_lattice as prev
from experiments.cale import pivot_ruler as ruler
from experiments.cale.causal_stats import check

ROOT = prev.ROOT
SEED = 284207
PRIOR = "01e3b89e4a0f7cb54998863dca5981f011ce870035291ce8fa061872cc7d2d8d"
AXES = prev.PRIOR
PANELS, FRAMES = prev.PANELS, prev.FRAMES
FAMILY = 4096
ARMS = (
    "native.clean",
    "native.swap",
    "axis",
    "rest",
    "plus",
    "minus",
    "back_plus",
    "back_minus",
    "B",
    "D",
    "common_plus",
    "common_minus",
    "random_plus",
    "random_minus",
)
PLAN = {
    "prior": PRIOR,
    "axes": AXES,
    "seed": SEED,
    "panels": PANELS,
    "frames": FRAMES,
    "arms": ARMS,
    "family": FAMILY,
    "question": "Is a predicted letter difference carried by a scalar before the layer 38 output projection, or is the remainder also needed? Does the downstream model read a constant B-D signal even on first questions or unrelated endings?",
    "input": "Four wordings and first/last on 96 fresh pairs per panel. Synthetic prompts, no selection. At the last position take head 5 x, peer y. Fix u=normalize(JD-JB) using 403 unit axes. Compare unchanged, full exchange y, x+P(y-x) and y+P(x-y) for P=uu^T. Apply the same scalar transfer in both backgrounds. Test removal in the exchanged background, then recover the original activation exactly. The prefix and other heads are fixed. Run the downstream layers and full vocabulary. Record displacements per recipient after BF16.",
    "dose": "For both x to axis and y to rest compare against both signed quarter turns of the realized displacement, coordinates paired by stable abs(original) order within a head. Require norm ratios and absolute cosines within .05 per worker, frame and aligned ending after rounding, with a nonzero aggregate for each. Record individual misses and zeros. Check each frame independently and require both questions and both wordings per verb for a paired claim. Report direct effects even if a separate contrast is ineligible.",
    "transfer": "Independently shift each unmodified x by +/-1 times u, the unit normalized sum JD+JB and a fixed random sign vector from Random(284207), projected off u and normalized. Same six doses everywhere. Check realized lengths within .05 of one and normalized absolute dots within .05 for each sign versus each control sign of the same polarity per row. Directional response is B-minus-D at +u minus at -u, with absolute superiority over the two control differences. Test first and last separately across all three panels. Compare the same fixed effect on each panel's own ordered letter gap against the BD effect. Do not require that the original and injected slopes agree. No assertion of zero or strict accuracy from margin.",
    "tests": "By endpoint orient the last-letter gap to recipient vs peer, keep these same labels for first. Loss = original gap minus intervened gap. Test last, and last minus first. Require full loss positive, axis loss and full minus rest positive, axis greater than rest, superiority over both matched controls for both directions. Relative capture requires axis >.8 full and |rest| <.2 full. Test separately equivalence of axis to full and rest to zero at +/-.05, and signed interaction full - axis - rest. Require axis effect greater than JE and AC by draw index on both metrics, with no sharing counted as independent. Also test loss against strongest alternative at last. Full vocabulary paired exact sign tests both directions vs native at both cues for all edits.",
    "gates": "All eight BD cells for each BD claim. Report unrelated panels independently. Original strict wins >=80/96 per ending, >=17 per block and positive mean lead in each of four 24-stem blocks for both endings. Each continuous contrast requires four positive means and two positive 1.2M stratified bootstrap lower bounds at .025/4096, exact sign same bound. No removal or reweighting. Use independent lists for later tests.",
}


def generate(seed, extra=()):
    seen, full = ruler.history()
    for source in (ruler, hinge, chord, prev, *extra):
        for x, y in source.pairs():
            seen.add(frozenset(x[:-1]))
            full.update(map(frozenset, (x, y)))
    check(
        (len(seen), len(full)) == (26368 + 288 * len(extra), 6720 + 576 * len(extra)),
        "prior inventory",
    )
    rng = random.Random(seed)
    out = []
    for panel in PANELS:
        pool = [
            t
            for t in itertools.combinations("ABCDEFGHIJKLMNOPQRSTUVWXYZ", 5)
            if set(t).isdisjoint(panel)
            and frozenset(t) not in seen
            and all(frozenset((*t, c)) not in full for c in panel)
        ]
        for t in rng.sample(pool, 96):
            stem = "".join(rng.sample(t, 5))
            pair = [stem + c for c in rng.sample(panel, 2)]
            seen.add(frozenset(stem))
            full.update(map(frozenset, pair))
            out.append(pair)
    return out


@lru_cache(maxsize=1)
def pairs():
    return generate(SEED)


@lru_cache(maxsize=1)
def _previous():
    return prev.spec()


def spec():
    return {
        "plan": lab_plan.digest(PLAN),
        "index": _previous()["index"],
        "prior": _previous(),
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
