"""284/285. Two reception sites in isolation, together and in the original computation."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_sites as prior
from experiments.cale.causal_stats import check

ROOT, timing = prior.ROOT, prior.timing
GROUPS = ("284", "285")
SEEDS = (280817, 280823)
PAST = prior.PAST + prior.panels()
A, B = prior.LINES
OTHER = tuple(i for i in range(7) if i not in (A, B))
CHOICES = {
    "none": (),
    "first": (A,),
    "second": (B,),
    "pair": (A, B),
    "rest": OTHER,
    "no.second": (A, *OTHER),
    "no.first": (B, *OTHER),
    "live": tuple(range(7)),
}
ARMS = (
    timing.ARMS[:8]
    + tuple(CHOICES)
    + (
        "rebuild",
        "move",
        "plus",
        "minus",
        "swap",
        "swap.first",
        "swap.second",
        "swap.prev",
        "swap.next",
        "neutral",
        "neutral.prev",
        "neutral.next",
        "zero",
        "zero.prev",
        "zero.next",
        "repair",
    )
)
I = {k: i for i, k in enumerate(ARMS)}
REPLAYS = (
    ("undo", "clean"),
    ("none", "post19"),
    ("rebuild", "pair"),
    ("repair", "clean"),
)
NEIGHBORS = {"": (A, B), ".prev": (A - 1, B - 1), ".next": (A + 1, B + 1)}


def panels():
    return timing.f.generate(SEEDS, PAST)


def terms(data):
    out = {}
    for l, x in data.items():
        for t in range(2):
            for m, k in timing.METRICS.items():

                def v(tag, x=x, k=k, t=t):
                    return x[tag][k][:, t]

                def add(name, y, absolute=False, l=l, t=t, m=m):
                    out[f"{l}.{name}.{t}.{m}"] = (
                        y,
                        0.5 if absolute and m == "wins" else 0,
                    )

                anchor = np.minimum(v("prefix"), v("post27"))
                add("abs", anchor, True)
                add(
                    "control",
                    anchor
                    - np.maximum.reduce([v(a) for a in ("clean", "rot+", "rot-")]),
                )
                add("late", v("post27") - v("post19"))
                add("live", v("live") - v("none"))
                add(
                    "pair",
                    v("pair")
                    - np.maximum.reduce(
                        [v(a) for a in ("none", "move", "plus", "minus")]
                    ),
                )
                add("loss", v("live") - v("rest"))
                for s, other in (("first", "second"), ("second", "first")):
                    add(s, v(s) - v("none"))
                    add("increment." + s, v("pair") - v(other))
                    add("drop." + s, v("live") - v("no." + s))
                delta = v("pair") - v("first") - v("second") + v("none")
                add("synergy", delta)
                field = "native" if m == "wins" else "gap"
                for op in ("zero", "neutral", "swap"):
                    # Loss of the unedited endpoint, even when the opposite endpoint fails.
                    best_control = np.minimum.reduce(
                        [
                            x[a][field][:, t]
                            for a in ("clean", op + ".prev", op + ".next")
                        ]
                    )
                    add("native." + op, best_control - x[op][field][:, t])
    check(len(out) == 128, "family")
    return out


PLAN = {
    "parent": lab_plan.digest(prior.PLAN),
    "groups": GROUPS,
    "seeds": SEEDS,
    "samples": panels(),
    "arms": ARMS,
    "replays": REPLAYS,
    "choices": CHOICES,
    "neighbors": NEIGHBORS,
    "read": "Same checkpoint, unpadded prompts, original errors counted. Position A is the newline after im_end, B after assistant. In the early context (source exchanged at 15, reset at 19) rerun layer 24 attention with the exchanged eight source states. Replace only linear head 3 input to out_proj at A, B and/or the other five sites. Rebuild the pair by restoring the other five original values and check 16 exact layers. Compare with moving its realized output to preceding sites and both norm-matched quarter turns.",
    "natural": "No prefix exchange in the last 12 arms. On the original pair, swap the two directions' H3 signals, replace by their mean or zero. At the same two sites and at both adjacent pairs separately. Swap singles descriptive. Restore deleted pair from intact native values. Report gate and each native loss over clean and both operation-matched neighboring losses independently of exchange results. Require both metrics. Zero alone does not prove a direction-specific effect.",
    "decision": "128 one-sided comparisons per panel, corrected .025/256 with trio_stats, four positive blocks and exact discrete or both continuous bounds. Require each wording's original gate. For early background additionally require both anchors above .5 wins and zero gap, above controls, late and live, pair over none and controls, live over rest, geometry. For each singleton separate solo gain, conditional gain given the other, and removal from full. Require both conditional gains for joint benefit. Superadditivity needs positive pair-first-second+none on both metrics as well. Require both panels. Report each wording and direction separately. No per-list filtering, no pooled rescue.",
}


def prepare(tok):
    seqs, records = [], []
    for w in panels():
        x, y = timing.f.prepare_for(tok, PLAN, (w, w))
        seqs.extend(x)
        records.extend(y["meta"])
    check(
        all(
            tuple(u[-7:]) == prior.SUFFIX
            for seq in seqs
            for pair in seq.values()
            for u in pair
        ),
        "sites",
    )
    return seqs, {"plan": lab_plan.digest(PLAN), "meta": records}


def inputs():
    return timing.f.inputs_for(
        "pair", PLAN, [w for w in panels() for _ in timing.PROMPTS]
    )


def metadata(job):
    check(type(job) is int and 0 <= job < 3, "job")
    return {
        "job": job,
        "plan": lab_plan.digest(PLAN),
        "inputs": lab_plan.digest(inputs()),
        "words": [w for g in panels() for _ in timing.PROMPTS for w in g[job::3]],
    }


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, meta = prepare(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(meta, indent=2))
