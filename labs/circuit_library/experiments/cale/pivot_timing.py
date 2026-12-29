"""271/272. Cross prompts and independently gate three temporal receiver paths."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_factor as f
from experiments.cale.causal_stats import check

ROOT = f.ROOT
GROUPS = ("271", "272")
PROMPTS = ("A", "B")
SEEDS = (280651, 280663)
BITS = tuple(f"{i:03b}" for i in range(8))
CELLS = tuple(f"{op}.{bits}" for bits in BITS for op in ("send", "block"))
CONTROLS = tuple(
    f"{key}.{early}" for early in (0, 1) for key in ("seps", "except", "plus", "minus")
)
ARMS = f.edge.r.old.TAGS + CELLS + CONTROLS
I = {k: i for i, k in enumerate(ARMS)}
REPLAYS = (
    ("undo", "clean"),
    *((f"send.{b}", f"block.{b}") for b in BITS),
    ("send.000", "clean"),
    ("send.100", "post19"),
    ("send.111", "post27"),
)
SITES = f.edge.r.REGIONS
EARLY = tuple(range(16, 20))
LATE = tuple(range(20, 28))
STEPS = EARLY + LATE
METRICS = {"wins": "other", "margin": "target_gap"}


def panels():
    return f.generate(SEEDS, f.existing() + f.panels())


def schedule(tag, i):
    """Return the alternative input branch and the set of recipients to overwrite."""
    check(i in STEPS and tag in ARMS[8:], "route")
    key, bits = tag.split(".")
    if key in ("send", "block"):
        use = SITES["all"] if i in EARLY and bits[0] == "1" else ()
        if i in LATE:
            use = tuple(k for k in SITES["all"] if bits[1 + int(k >= 11)] == "1")
        if key == "block":
            return "clean", tuple(k for k in SITES["all"] if k not in use)
        return "prefix", use
    if i in EARLY:
        return "prefix", SITES["all"] if bits == "1" else ()
    if key == "seps":
        return "prefix", SITES["seps"]
    if key == "except":
        return "prefix", tuple(k for k in SITES["all"] if k not in SITES["seps"])
    return ("rot+" if key == "plus" else "rot-"), SITES["tail"]


def contrasts(x, t, k):
    def v(tag):
        return x[("send." + tag) if tag in BITS else tag][k][:, t]

    def best(*names):
        return np.maximum.reduce([v(n) for n in names])

    control = best("clean", "rot+", "rot-")
    out = {
        "prefix.abs": v("prefix"),
        "prefix.control": v("prefix") - control,
        "post27.abs": v("111"),
        "post27.control": v("111") - control,
        "later.delta": v("111") - v("100"),
        "early.delta": v("110") - v("010"),
        "data.delta": v("110") - v("100"),
    }
    for bit in ("0", "1"):
        a = bit + "01"
        b = bit + "10"
        out.update(
            {
                f"tail{bit}.abs": v(a),
                f"tail{bit}.control": v(a)
                - best(bit + "00", "seps." + bit, "plus." + bit, "minus." + bit),
                f"tail{bit}.remove": v(bit + "11") - v(b),
                f"tail{bit}.specific": v("except." + bit) - v(b),
            }
        )
    check(len(out) == 15, "per-direction tests")
    return out


def terms(a, b):
    out = {}

    def delta(x, one, two, t, k):
        return x["send." + one][k][:, t] - x["send." + two][k][:, t]

    for m, k in METRICS.items():
        for label, x in zip(PROMPTS, (a, b), strict=True):
            for t in (0, 1):
                for name, v in contrasts(x, t, k).items():
                    high = m == "wins" and name.endswith(".abs")
                    out[f"{label}.{name}.{t}.{m}"] = (v, 0.5 if high else 0.0)
            out[f"direction.{label}.{m}"] = (
                delta(x, "111", "110", 1, k) - delta(x, "111", "110", 0, k),
                0,
            )
        out[f"wording.data.{m}"] = (
            delta(b, "110", "100", 0, k) - delta(a, "110", "100", 0, k),
            0,
        )
        out[f"wording.tail.{m}"] = (
            delta(a, "111", "110", 0, k) - delta(b, "111", "110", 0, k),
            0,
        )
    check(len(out) == 128, "family")
    return out


PLAN = {
    "parent": lab_plan.digest(f.PLAN),
    "groups": GROUPS,
    "seeds": SEEDS,
    "samples": panels(),
    "prompts": f.edge.r.prior.SPLITS[0][1],
    "alternate": f.edge.r.prior.SPLITS[1][1],
    "arms": ARMS,
    "replays": REPLAYS,
    "schedules": {tag: [schedule(tag, i) for i in STEPS] for tag in ARMS[8:]},
    "question": "Does right-to-left depend more on late reads into trailing tokens than left-to-right? Are those reads selective even without the earlier interval? Does prompt B increase the late list increment for left-to-right?",
    "design": "Two disjoint panels, each 96 fresh unordered sets with both Korean templates and directions on each list. No correct-only filtering. Same 64-row unpadded invocation per wording and list. Score sole first token winners over the vocabulary. Opposite endpoint attainment is separate from correctness before intervention.",
    "bits": "Source is the last eight pre-list states exchanged after layer 15. Each bit opens only reads of the changed source, via attention input recomputation. E at 16..19 to all 18 positions. D at 20..27 to 11 list positions. T at 20..27 to seven trailing format positions. All other reads use native prefix. Matched sender held unaltered in send and exchanged in block. Block reruns the complementary positions. At exit 27 replace the prefix with clean in every routing arm. Require equality of both implementations after every affected layer on post-list states and fully after 27. Seps and except use seven delimiters only or all but delimiters. Plus and minus use either rotation trajectory for late tail reads alone.",
    "gate": "Both unedited sides in each template >=80/96 and >=17/24 per block with positive gap. Each directional anchor needs prefix and 111 above absolute and per-item strongest clean or rotation, plus 111 over 100. Tail at each E level requires absolute, over per-item best E00 or delimiter or either rotation, E11 over E10, and all-but-delimiters over E10. Early gain compares 110 with 010. Data gain compares 110 with 100. Neither gain requires the other. Both active paths can reach the target on one list only when 100 loses and 101,110,111 all win. Report all response patterns descriptively.",
    "contrasts": "After the anchors, test the direction difference of 111 minus 110 (right-to-left greater) for A and B separately and template differences on the same left-to-right lists (110 minus 100 greater in B, 111 minus 110 greater in A). Anchor both directions for direction and both templates for wording. Require both panels per claim. Never infer a component effect from a contrast between effects.",
    "statistics": "128 one-sided tests per panel. Sole wins and gap versus best competitor both required, four consecutive blocks of 24 must each exceed threshold, plus corrected lower bound above threshold at 0.025/256 using trio_stats exact stratified discrete and both fixed 1.2M continuous resamples. Absolute >0.5 wins and >0 gap. Every contrast >0. No pooling, isolated direction and template labels. No weight or unique mediation claim.",
}


def prepare(tok):
    seqs = []
    meta = []
    for words in panels():
        pair, spec = f.prepare_for(tok, PLAN, (words, words))
        seqs.extend(pair)
        meta.extend(spec["meta"])
    return seqs, {"plan": lab_plan.digest(PLAN), "meta": meta}


def inputs():
    groups = [w for w in panels() for _ in PROMPTS]
    obj = f.inputs_for("timing", PLAN, groups)
    check(len(obj["meta"]) == 4, "metadata")
    return obj


def metadata(job):
    return {
        "plan": lab_plan.digest(PLAN),
        "inputs": lab_plan.digest(inputs()),
        "job": job,
        "words": [w for group in panels() for _ in PROMPTS for w in group[job::3]],
    }


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, meta = prepare(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(meta, indent=2))
