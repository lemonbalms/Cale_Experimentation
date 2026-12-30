"""New independent lists for three simultaneous pairs of vocabulary edits."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_cedar as fit
from experiments.cale import pivot_lyra as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, PANELS, FRAMES = fit.ROOT, fit.PRIOR, fit.PANELS, fit.FRAMES
NATIVE, FULL, STATES, IDS = fit.NATIVE, fit.FULL, fit.STATES, fit.IDS
CALIBRATION = "bf2cd3d074a7c05130e30f555fdceb85b62551bc695be6f4988db320bfe02ca7"
SEED = 287191
FAMILY = 16384
CONTROLS = (FULL, "core", "back")
ARMS = (
    NATIVE,
    FULL,
    "core",
    "rest",
    *(k + "." + s for k in CONTROLS for s in ("plus", "minus")),
)
SOURCES = ("core", "core.plus", "core.minus")
HELD = tuple(k + ".7" for k in SOURCES)
SUFFIXES = ("", "_plus", "_minus")
MODES = tuple(k + "." + dose for k in fit.METHODS for dose in ("1", "2"))
EDITED = tuple(m + s for m in MODES for s in SUFFIXES)
SCOPES = ("own", "joint")
PLAN = {
    "version": 427,
    "seed": SEED,
    "frames": FRAMES,
    "panels": PANELS,
    "arms": ARMS,
    "held": HELD,
    "modes": MODES,
    "edits": EDITED,
    "family": FAMILY,
    "sample": "96 independent pairs each for BD, JE and AC, two letter orders, four wordings and both first/last cues. Only the last token of the list differs. Exclude all previously used stem and complete sets through 424, and all four middle sets used in 421 and 424. No repeated middle across panels. JE and AC start with B or D alternately with no other B or D, as in 418. Retain all trials.",
    "427": "On the held-out lists repeat the layer 38 stream 0+2 axis transfer, full and complementary rescues against both rotations, also holding fixed the 38 MLP and 39 attention and MLP contributions. Strict top-one across the full vocabulary. T = originally correct then opposite endpoint wins. Require eligibility on both cues (80/96 and 17/24 per block with positive average margins). T over zero, both rotations and first cue T with correct loss and 95% original first wins kept. Core conditioned on full and restoration of core in full reducing T vs full and both reverse turns and restoring correct vs full. Held additionally requires live. Both rotations matched by worker and ending at 5 percent, report individual misses.",
    "428": "Install opposite signed BF16 row edits at both 426 radii with both rotated controls on the same sample. For every state evaluate actual edits to (i) own two, (ii) foreign four and (iii) all six. Joint logits must reproduce isolated edited logits exactly, the remainder must be invariant, verify restoration from a private copy after every frame. Require realized radii, control angles and norms within 0.05 and leakage on any of the 48 means <=0.05 logits per row. Separately gate live and held on 427. Require oriented clean minus swapped gap attenuation above 1 logit, T suppression and actual correct gain vs unchanged and both rotations. Require 95 percent clean correct retention on both cues. Strong = 90 percent clean target gaps within 1 logit and 95 percent of original transfers restored as in 425. Report clean and restored intersection and retention of the answer under first cue.",
    "429": "Compare regularized directions with mean-only on absolute clean drift, both signs paired. For interventions on all six rows vs the matching two count lost or gained correct on original and exchanged examples and recovery with clean retention. Report foreign-only changes and any clean correct lost on either cue. Descriptive non-interference gate requires exact agreement on every top-one decision including ties in own vs joint, plus unchanged predictions for foreign alone, on all three states and first cue. Never infer equivalence from failure to reject.",
    "statistics": "24 last endpoints across 3 panels. Exact one-sided paired sign tails on 96 stems per cell strictly below .025/16384 with net positive differences in all four blocks of 24. No pooling for decisions. All 8 cells per pair for each claim. No choosing axes or dose post hoc.",
}


@lru_cache(maxsize=1)
def pairs():
    seen, full, middle = old.history()
    for pair in old.pairs():
        for w in pair:
            seen.update((frozenset(w[:-1]), frozenset(w[1:])))
            full.add(frozenset(w))
            middle.add(frozenset(w[1:5]))
    check(len(middle) == 192, "history")
    rng = random.Random(SEED)
    out = []
    for panel in PANELS:
        pool = list(
            itertools.combinations(
                [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in panel], 5
            )
        )
        rng.shuffle(pool)
        count = 0
        for stem in pool:
            lead = "" if panel == "BD" else "BD"[count % 2]
            if lead and (lead not in stem or "DB"[count % 2] in stem):
                continue
            if frozenset(stem) in seen or any(
                frozenset((*stem, c)) in full for c in panel
            ):
                continue
            rest = [c for c in stem if c != lead]
            s = lead + "".join(rng.sample(rest, len(rest)))
            mid = frozenset(s[1:])
            if mid in middle:
                continue
            words = [s + c for c in rng.sample(panel, 2)]
            out.append(words)
            full.update(map(frozenset, words))
            middle.add(mid)
            seen.add(frozenset(stem))
            count += 1
            if count == 96:
                break
        check(count == 96, "sample")
    return out


@lru_cache(maxsize=1)
def spec():
    prev = old.spec()
    return {
        "prior": prev,
        "index": prev["index"],
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(pairs()),
        "calibration": CALIBRATION,
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
