"""Signed response curve of a fixed direction from independent Korean pairs."""

from experiments.cale import causal_crosscue as prior

NAME = "dose-98"
SEED = 280148
BATCH = 4
weight = prior.weight
project = prior.project
LEVELS = {"quarter": 0.25, "half": 0.5, "full": 1.0}
SIGNS = {"plus": 1, "minus": -1}
EDITS = tuple(k + "_" + s for k in LEVELS for s in SIGNS)
CONTROLS = tuple(a + "_" + c for a in EDITS for c in ("a", "b"))
ARMS = ("base", "noop", *EDITS, *CONTROLS)
RULES = {k: prior.RULES[k] for k in ("model", "fit", "basis")} | {
    "seed": SEED,
    "tokens": prior.fit.HASHES[SEED],
    "arms": list(ARMS),
    "levels": LEVELS,
    "signs": SIGNS,
    "source": "Frozen R1 raw mean from gridfit-91 at L19 list+options. Both signs on both native particles at each dose regardless of question, on 48 lists, including all four receivers and both endings. Base and duplicate noop. Each realized signed edit has hidden-coordinate rotations by 257 and 911 matched within 3% after BF16 rounding. Record actual even leakage relative to odd L19 change.",
    "metrics": "Physical gap = last minus first logits. R=R1 gap. D=L1 gap minus L4 gap. P and M are actual changes for + and - on each origin. Even=(P+M)/2, odd=(P-M)/2. Keep per particle readouts as well as primary stimulus-balanced averages of each contrast over the two origins within every list. No averaging over endings, lists for separate panels, or cohorts for decisions. Report physical shifts and strict A-D winners including ties on all receivers.",
    "claims": "For each dose test D even and R odd (primary), sign-consistency (D plus and D minus jointly positive; R plus positive and R minus negative jointly), dominance (D even over both signs of D odd; R odd over both signs of R even). Require the primary and each additional contrast against zero and both absolute corresponding rotation contrasts. Also check full minus half and full minus quarter for D even, and departures from proportionality D even(full) minus 2x half or 4x quarter and R odd(full) minus 2x half or 4x quarter. Scaling tests use paired differences with the same two controls and require the full primary. No inference from a nonsignificant result.",
    "decision": "Bonferroni over 24 claims (6 per dose and 6 scaling). Two-sided 1-0.05/24 percentile intervals, 10000 paired bootstrap draws preserving each 24-list panel, both panel means and lower limits positive. Report origin-specific and balanced passes separately. Only a balanced primary independently passing both endings on both cohorts can proceed to L23 via/cut/replay. Use full if supported, otherwise the largest passing dose. No claim of sign-consistency, per-origin generality, physical storage or correctness from a primary pass. A prior diagonal test from polarity-96 is not being reclassified.",
    "choice": "Record all strict counts. For R1 spot-check simultaneous two-particle changes from mirror on 에서 and correct on 부터 to opposite winners at native + and - respectively, with both controls keeping both winners; intersect endings on the same list, require at least one in each panel on each trial. Keep separate from logit evidence.",
}


def rows():
    return prior.fit.fresh(SEED)


def contract():
    return prior.fit.prior.screen.design.seal(rows(), RULES)
