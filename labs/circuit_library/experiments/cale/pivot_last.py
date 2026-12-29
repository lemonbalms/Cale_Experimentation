"""290–293. Locate reads into the final token by closing sender rows before attention."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_format as fmt
from experiments.cale.causal_stats import check

p = fmt.p
ROOT, timing = p.ROOT, p.timing
GROUPS = {"last": ("290", "291"), "windows": ("292", "293")}
SEEDS = {"last": (280891, 280913), "windows": (280921, 280939)}
WINDOWS = {
    "last": ((25,), (26,), (27,)),
    "windows": (tuple(range(25, 28)), tuple(range(28, 32)), tuple(range(32, 40))),
}
BITS = tuple(f"{i:03b}" for i in range(8))
REPAIRS = ("repair.0", "repair.1", "repair.2")
ARMS = timing.ARMS[:8] + (
    "first",
    "pair",
    "second",
    "prev",
    "next",
    "plus",
    "minus",
    "late",
    *BITS,
    *REPAIRS,
    "sender",
    "middle",
    "native",
    "native.prev",
    "native.next",
)
I = {tag: k for k, tag in enumerate(ARMS)}
PAST = p.PAST + p.panels() + fmt.samples("fixed") + fmt.samples("shift")


def panels(key):
    known = PAST if key == "last" else PAST + panels("last")
    return timing.f.generate(SEEDS[key], known)


def masks(group):
    check(group in (0, 1, 2), "reader")
    out = {x: (-3, -2) for x in BITS if x[group] == "0"}
    out[REPAIRS[group]] = (-3, -2)
    out.update(sender=(-2,), middle=(-3,))
    return out


def specification(key):
    return {
        "parent": lab_plan.digest(fmt.plan("shift")),
        "groups": GROUPS[key],
        "samples": panels(key),
        "seeds": SEEDS[key],
        "key": key,
        "final_only": ("000",) if key == "windows" else (),
        "arms": ARMS,
        "windows": WINDOWS[key],
        "closed": [masks(k) for k in range(3)],
        "replays": (
            ("undo", "clean"),
            ("000", "first"),
            *((r, "111") for r in REPAIRS),
            *((("111", "pair"), ("011", "late")) if key == "windows" else ()),
        ),
        "source": "Original seven-token suffix. Read layer-24 linear head 3 on the post19 background with the exchanged eight upstream states. Compare its two newline sites jointly vs just the first. The second site is at -3. Controls move only its projected change to -4 and -2 or rotate it either way on the first-only background. Check norm ratio +/-3% and absolute cosine below .03 for rotations. Original clean swap at -3 and both neighbors uses no upstream edit.",
        "reader": "All eight bit patterns start with both newline changes. A zero recomputes that module with -3 and -2 from the first-only trajectory, keeping the actual final query. Replace only final attention output. Source histories carry on undisturbed. Sender and middle allow only -3 or only -2 respectively into the final read. Each repair makes the blocked attention read, then restores the unblocked final output before residual addition. Check all later states and scores. Record actual pre-repair damage. No switching of MLP, gates or weights.",
        "cut": "At exit 27 restore every position except the final one from first-only in last study masked arms. In windows, gate all reads through 39 and never reset those arms. Both studies also reset only the final state to first-only at 27 in late. Demand 000=first at the final state of every reader and for all states after clamping in last only. In windows the sender history must remain intact. Demand repair=111 on every state. In windows additionally demand 111=pair and 011=late. Require unchanged earlier positions and exact final-state checks during interventions.",
        "decision": "Within each panel 128 one-sided contrasts for two wordings and directions, wins and strongest-rival margin, trio_stats .025/256 and four positive strata. Each phase separate. Require both panels, no original misses removed. Require original gate in both directions for that wording. Require post27 absolute and above controls, pair over first, pair over moved and rotated controls, geometry. Report early and late separately. For each gate distinguish adding alone from dropping from all. Require 111 over first in last, and corresponding nonzero pre-repair effects. Unique precedence needs both comparisons. Direct or middle requires beating both first and competing row. Native swap judged independently by loss vs original and both neighbors. No equivalence inferred from failed tests.",
    }


class Study:
    ROOT = ROOT
    timing = timing
    ARMS = ARMS
    I = I

    def __init__(self, key):
        self.key = key
        self.PLAN = specification(key)
        self.GROUPS = GROUPS[key]
        self.REPLAYS = self.PLAN["replays"]
        self.FINAL_ONLY = self.PLAN["final_only"]
        self.steps = {
            layer: k for k, group in enumerate(WINDOWS[key]) for layer in group
        }
        self.HOOKS = len(self.steps) + 1
        self.RECOVERY = 13 if key == "last" else 1

    def panels(self):
        return self.PLAN["samples"]

    def prepare(self, tok):
        seqs, records = [], []
        for w in self.panels():
            x, y = timing.f.prepare_for(tok, self.PLAN, (w, w))
            seqs.extend(x)
            records.extend(y["meta"])
        check(
            all(
                tuple(u[-7:]) == p.prior.SUFFIX
                for seq in seqs
                for pair in seq.values()
                for u in pair
            ),
            "tail",
        )
        return seqs, {"plan": lab_plan.digest(self.PLAN), "meta": records}

    inputs = fmt.Study.inputs
    metadata = fmt.Study.metadata


def terms(key, data):
    out = {}
    for l, x in data.items():
        for t in range(2):
            for m, k in timing.METRICS.items():

                def v(tag, k=k, x=x, t=t):
                    return x[tag][k][:, t]

                def add(name, val, threshold=0, l=l, t=t, m=m):
                    out[f"{l}.{name}.{t}.{m}"] = (val, threshold)

                add("anchor", v("post27"), 0.5 if m == "wins" else 0)
                add(
                    "control",
                    v("post27")
                    - np.maximum.reduce(
                        [v(s) for s in ("clean", "rot+", "rot-", "post19")]
                    ),
                )
                add("second", v("pair") - v("first"))
                add(
                    "specific",
                    v("pair")
                    - np.maximum.reduce(
                        [v(s) for s in ("prev", "next", "plus", "minus")]
                    ),
                )
                if key == "last":
                    add("early", v("111") - v("first"))
                    add("late", v("late") - v("first"))
                    add("drop.early", v("pair") - v("late"))
                else:
                    add("late", v("late") - v("first"))
                    add("drop.late", v("pair") - v("100"))
                    add("early.dominant", v("100") - v("011"))
                for i, solo in enumerate(("100", "010", "001")):
                    add("solo." + str(i), v(solo) - v("first"))
                    add("drop." + str(i), v("111") - v(f"{7 - int(solo, 2):03b}"))
                for site, comp in (("sender", "middle"), ("middle", "sender")):
                    add(site, v(site) - np.maximum(v(comp), v("first")))
                f = "native" if m == "wins" else "gap"
                add(
                    "native",
                    np.minimum.reduce(
                        [x[s][f][:, t] for s in ("clean", "native.prev", "native.next")]
                    )
                    - x["native"][f][:, t],
                )
    check(len(out) == 128, "family")
    return out


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, meta = Study(sys.argv[1]).prepare(
            preflight.check_tokenizer(Path(sys.argv[2]))
        )
    print(json.dumps(meta, indent=2, ensure_ascii=False))
