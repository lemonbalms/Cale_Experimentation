"""346–349. Hold the recipient fixed and vary which rival supplied half a head state."""

import hashlib
import itertools
import json
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path
from string import ascii_uppercase as ABC

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_midpoint as prior
from experiments.cale.causal_stats import check

ROOT, LAYERS = prior.ROOT, prior.LAYERS
ORDER = prior.previous.p.prior.prior.prior.ORDER
GROUPS = {"last": ("346", "347"), "first": ("348", "349")}
ARMS = (
    "clean",
    "with1",
    "with2",
    "with3",
    "without1",
    "without2",
    "without3",
    "center",
    "zero",
    "ctrl1",
    "ctrl2",
    "ctrl3",
    "ctrl.center",
    "ctrl.zero",
    "rivals",
    "undo",
)
I = {k: i for i, k in enumerate(ARMS)}
FAMILY = 512
SEED = 281747


def history():
    old, seen = prior.history()
    for panel in prior.PLAN["panels"][1:]:
        for a, b in panel:
            old.update((frozenset(a), frozenset(b)))
            seen.add(frozenset(a[:3]))
    check((len(old), len(seen)) == (9688, 1568), "history")
    return old, seen


def groups():
    old, seen = history()
    panels = [[], []]
    rng = random.Random(SEED)
    # A 1,2,3,4 split ran out of disjoint word sets before any model execution.
    for n in (2, 3, 3, 4):
        available = []
        for prefix in itertools.combinations(ABC, 3):
            if frozenset(prefix) in seen:
                continue
            eligible = [
                v for v in ABC if v not in prefix and frozenset((*prefix, v)) not in old
            ]
            front = [v for v in eligible if v < "W"]
            back = [v for v in eligible if v >= "W"]
            if len(front) >= 4 - n and len(back) >= n:
                available.append((prefix, front, back))
        rng.shuffle(available)
        count = 0
        for prefix, front, back in available:
            front = [v for v in front if frozenset((*prefix, v)) not in old]
            back = [v for v in back if frozenset((*prefix, v)) not in old]
            if len(front) < 4 - n or len(back) < n:
                continue
            ending = rng.sample(front, 4 - n) + rng.sample(back, n)
            rng.shuffle(ending)
            stem = "".join(rng.sample(prefix, 3))
            words = [stem + c for c in ending]
            panels[count % 2].append(words)
            old.update(frozenset(w) for w in words)
            seen.add(frozenset(prefix))
            count += 1
            if count == 48:
                break
        check(count == 48, f"insufficient prefixes for group {n}, found {count}")
    check((len(old), len(seen)) == (10456, 1760), "reused quartet")
    return panels


PLAN = {
    "previous": "136405d1d99b3e2cb8999a903640f00559996f5d4985150c1045e9e703e6c0ab",
    "groups": GROUPS,
    "arms": ARMS,
    "seed": SEED,
    "family": FAMILY,
    "panels": groups(),
    "sentinels": prior.PLAN["panels"][0],
    "template": prior.PLAN["template"],
    "layers": LAYERS,
    "selection": "192 disjoint prefix sets and 768 fresh unordered word sets. Four availability strata contain 2,3,3,4 of WXYZ among the 4 possible endings. The reservoir is alphabetically skewed. 24 prefixes per stratum in each panel. First and last ask about the same quartets. Prior 64 pairs only check model identity.",
    "question": "The common term for a pair depends on both candidate identities. Does changing its absent partner at fixed recipient favor precisely that rival over the two others, or only reduce answer confidence irrespective of partner? Does a shared penalty survive averaging all four states?",
    "intervention": "Each arm uses the same four natural prompts with one cue. At the last row of 34.out_proj vary heads 18+19 only. For each receiver i and cyclic rival j, with-j averages i,j and without-j averages the other two. Center is the FP32 mean over all four, rivals over the three unused inputs. Zero the pair. Repeat with-j, center and zero on 28+29. Cast once to BF16. Restore the pair from a separate unmodified copy after zeroing. Require identical prefixes, pre-intervention values, restoration states through layer 39 and full recorded scores. Collect actual perturbation distances and check every target changed.",
    "identity": "For each j compare j with the two other rivals in the SAME arm. Average over all j and i inside each prefix, cancelling fixed output-letter bias. Test positive with, negative without, with minus ctrl and with minus without in the last cue. Test all four contrasts again as last minus first. This is partner-specific logit evidence, not a claim that unedited inference needs the partner or the head. Include individual receiver positions as diagnostics.",
    "common": "Test center vs zero and clean vs zero for reduction of own vs strongest competitor gap, increase in mean rival vs own, and both above the corresponding 28+29 contrasts. A shared penalty requires all four center comparisons plus zero above separate natural on own gap. Compare center vs zero on rival vs excluded letters and excluded letters vs own separately. Test last minus first on center comparisons. Test rivals vs center on mean rival vs own and own loss.",
    "verdict": "Apply the native eligibility of 344 to all 4 receiver slots and both layouts on both cohorts. Score strict vocabulary wins separately. Use exact integer contrasts for wins scaled as sums, not independent samples. Require all 4 positive stratum means in each cohort plus two one-sided lower tails above zero for continuous values (1.2M each), exact for discrete. Use .025/512 per test. Cue effects require positive primary effects. No post hoc change of roles, thresholds, sampling or direction.",
}


def inputs(tok):
    sentinel = [s for pair in PLAN["sentinels"] for s in pair]
    words = [w for panel in PLAN["panels"] for items in panel for w in items]
    seq, meta = ORDER.prepare(tok, sentinel + words, PLAN["template"])
    check(len(seq) == 896 and meta["length"] == 61 and meta["cue"] == -20, "layout")
    for panel in PLAN["panels"]:
        for words in panel:
            for a, b in itertools.combinations(words, 2):
                for x, y in zip(seq[a], seq[b], strict=True):
                    check(
                        [i for i in range(61) if x[i] != y[i]] == [52],
                        "quartet alignment",
                    )
    return seq, {"plan": lab_plan.digest(PLAN), "meta": meta}


def frozen():
    check(
        hashlib.sha256((ROOT / "pivot-midpoint.json").read_bytes()).hexdigest()
        == PLAN["previous"],
        "prior report",
    )
    metadata = preflight.read(ROOT / "pivot-quartet-inputs.json")
    check(metadata["plan"] == lab_plan.digest(PLAN), "plan changed")
    return metadata


class Study:
    ARMS, I, LAYERS, PAIRS = ARMS, I, LAYERS, prior.PAIRS
    frozen = staticmethod(frozen)

    def __init__(self, name):
        self.name = name
        self.GROUPS = GROUPS[name]

    def samples(self):
        return [PLAN["sentinels"], *PLAN["panels"]]

    def inputs(self, tok):
        seq, meta = inputs(tok)
        cue = int(self.name == "last")
        # Four distinct recipients per evaluation trial. Calibration retains both cues.
        for panel in PLAN["panels"]:
            for items in panel:
                for w in items:
                    seq[w] = [seq[w][cue]]
        return seq, meta

    def metadata(self, job):
        check(job in range(3), "job")
        return {
            "job": job,
            "cue": self.name,
            "plan": lab_plan.digest(PLAN),
            "input": lab_plan.digest(frozen()),
            "pairs": [g[job::3] for g in PLAN["panels"]],
            "arms": list(ARMS),
        }


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, meta = inputs(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(meta, indent=2))
