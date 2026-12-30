"""338–341. Separable physical blocks vs the natural, unmodified final-row signal."""

import hashlib
import itertools
import json
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path
from string import ascii_uppercase

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_conduit as p
from experiments.cale.causal_stats import check

ROOT, LAYERS = p.ROOT, p.LAYERS
PAIRS = ("WP", "YH", "ZN", "XA")
SEED, FAMILY = 281683, 512
GROUPS = {"split": ("338", "339"), "exchange": ("340", "341")}
BLOCKS = {"off": [18, 19], "other": [28, 29], "h18": [18], "h19": [19]}
ARMS = {
    "split": (
        "clean",
        "rest",
        "open",
        *(k + "." + r for k in (*BLOCKS, "back") for r in ("rest", "open")),
        "native.off",
        "native.other",
        "undo",
    ),
    "exchange": (
        "clean",
        "full",
        "pair",
        "complement",
        "h18",
        "h19",
        "other",
        "turn",
        "reverse",
        "off",
        "alt",
        "off18",
        "off19",
        "repair",
        "back",
        "undo",
    ),
}


def history():
    old, seen = p.history()
    for group in p.PLAN["panels"]:
        for a, b in group:
            old.update((frozenset(a), frozenset(b)))
            seen.add(frozenset(a[:3]))
    check((len(old), len(seen)) == (8792, 1120), "history")
    return old, seen


def samples():
    old, seen = history()
    panels = [[], [], []]
    for pair in PAIRS:
        rng = random.Random(SEED)
        pool = [
            t
            for t in itertools.combinations(ascii_uppercase, 3)
            if not set(pair).intersection(t)
            and frozenset(t) not in seen
            and all(frozenset((*t, v)) not in old for v in pair)
        ]
        for j, t in enumerate(rng.sample(pool, 64)):
            prefix = "".join(rng.sample(t, 3))
            panels[0 if j < 16 else 1 + (j - 16) // 24].append(
                [prefix + c for c in pair]
            )
            seen.add(frozenset(t))
            old.update(frozenset((*t, v)) for v in pair)
    check((len(old), len(seen)) == (9304, 1376), "reused context")
    return panels


PLAN = {
    "previous": "d87cef1af5f73e7b5ff494ab90026ad51cc2ec0665c4db38918c8318464ea873",
    "panels": samples(),
    "seed": SEED,
    "pairs": PAIRS,
    "groups": GROUPS,
    "arms": ARMS,
    "layers": LAYERS,
    "key": p.KEY,
    "blocks": BLOCKS,
    "family": FAMILY,
    "template": p.PLAN["template"],
    "question": "Do columns 18 and 19 mediate the 34th layer increment more than 28 and 29? Is the same signal used in the intact model when its two actual inputs differ only in the final letter?",
    "sampling": "16 new calibration pairs and two independent cohorts of 24 pairs per contrast. 338 and 340 reuse the first cohort, 339 and 341 the second. Use both directions and both instructions for every item. Never select heads, items or thresholds from outcomes.",
    "split": "Use the 336 aligned layout with a fresh fitted displacement. Compare 34 on top of five companions at dose 1 with those five alone. Disconnect later access to the altered penultimate state. At the last position only, zero the physical 128-column blocks indicated, with untouched blocks identical. Restore the focal pair from independent checkpoint bytes and require exact replay. Assay the unmodified histories separately with each pair disabled. 28 and 29 match the number of columns only.",
    "exchange": "Use the identical upstream batch as 338 through layer 33 then copy the clean arm to all slots. Check the duplicate states before replacing them. No edited history enters 34 and no later write is altered. At the input of 34.out_proj transplant the other actual prompt's final normalized and gated vector, either all, 18+19, everything except 18+19, 18, 19, or 28+29. Restore the missing pair in the complement to reconstruct full. Use opposite quarter turns of the measured pair output change, matched after BF16 as in 332. Direct ablations use the same checkpoint blocks as 338. Replay all later hidden states of full vs repair, clean vs undo and checkpoint restore. Compare actual unmodified projection endpoints across layouts by digest. Report downstream drift without pooling layouts.",
    "tests": "Apply base native gates for both cues and directions including a separate natural batch. Test each role and metric separately in both panels. Use L=other minus own last-letter logit and unique other last-letter wins; use own-vs-best-alternative margin and own unique wins for native damage. Split primary: positive full increment, loss after 18+19 zeroing positive and above half the increment and above loss with 28+29 removed (direct difference). Test loss after removing each individual head, their difference both ways and supra/subadditivity separately. Exchange primary: full minus clean positive; pair minus clean and full minus complement positive, above half the full effect, and each above both rotated changes from clean and the other pair. Test 18 and 19 separately vs clean. Cue selectivity requires more effect on last than first. For native damage require own degradation against clean, natural and other ablation, in both layouts; test singleton damage against clean and natural in exchange only. Require all relevant integrity checks. No implication of exclusive storage from a logit effect.",
    "statistics": "512 one-sided tests at .025/512 total per-test alpha across both designs, cohorts, directions and metrics. Each contrast must have positive means in all four letter strata and positive lower tail. Use trio_stats two 1.2M stratified draws for continuous contrasts, exact bootstrap for integer contrasts including doubled half tests. No exclusion on control failure. Separate cue, native, single-head, score and winner decisions. If rotation controls fail retain the unadjusted effects separately.",
}


def inputs(tok):
    seq, meta = p.prior.prior.prior.ORDER.prepare(
        tok,
        [w for group in PLAN["panels"] for ab in group for w in ab],
        PLAN["template"],
    )
    check(len(seq) == 512 and meta["length"] == 61 and meta["cue"] == -20, "layout")
    for group in PLAN["panels"]:
        for a, b in group:
            for u, v in zip(seq[a], seq[b], strict=True):
                check([i for i in range(61) if u[i] != v[i]] == [52], "token drift")
    return seq, {"plan": lab_plan.digest(PLAN), "meta": meta}


def frozen():
    check(
        hashlib.sha256((ROOT / "pivot-aligned.json").read_bytes()).hexdigest()
        == PLAN["previous"],
        "previous report",
    )
    meta = preflight.read(ROOT / "pivot-split-inputs.json")
    check(meta["plan"] == lab_plan.digest(PLAN), "changed plan")
    return meta


class Study(p.Study):
    PAIRS = PAIRS
    inputs = staticmethod(inputs)
    frozen = staticmethod(frozen)

    def __init__(self, name):
        self.name = name
        self.key = "columns" if name == "split" else name
        self.GROUPS = GROUPS[name]
        self.ARMS = ARMS[name]
        self.I = {k: i for i, k in enumerate(self.ARMS)}

    def samples(self):
        return PLAN["panels"]

    def metadata(self, job):
        check(job in range(3), "job")
        return {
            "job": job,
            "input": lab_plan.digest(frozen()),
            "plan": lab_plan.digest(PLAN),
            "pairs": [g[job::3] for g in self.samples()[1:]],
            "arms": list(self.ARMS),
        }


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, m = inputs(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(m, indent=2))
