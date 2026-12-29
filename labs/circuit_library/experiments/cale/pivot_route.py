"""294–297. Cross sender identity with the late interval and reader type."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_last as last
from experiments.cale.causal_stats import check

ROOT, timing = last.ROOT, last.timing
GROUPS = {"span": ("294", "295"), "kind": ("296", "297")}
SEEDS = {"span": (280949, 280967), "kind": (280979, 280997)}
PAST = last.PAST + last.panels("last") + last.panels("windows")
WINDOWS = {
    "span": ((32, 33, 34, 35), (36, 37, 38, 39)),
    "kind": ((35, 39), (32, 33, 34, 36, 37, 38)),
}
CELLS = tuple(f"{i:04b}" for i in range(16))
REPAIRS = {f"repair.{e}.{site}": (e + "111", site) for e in "01" for site in (-3, -2)}
# At exit 24 repurpose four temporary computations and thirteen other rows.
# 9 holds the original two-newline signal. 8 and 11:15 retain the controls.
ARMS = (
    *last.ARMS[:6],
    "0000",
    "post27",
    "first",
    "1111",
    "0001",
    *last.ARMS[11:15],
    *CELLS[2:15],
    *REPAIRS,
)
I = {s: i for i, s in enumerate(ARMS)}
REPLAYS = (
    ("undo", "clean"),
    ("0000", "first"),
    *((r, s) for r, (s, _) in REPAIRS.items()),
)
FAMILY = 512


def panels(key):
    known = PAST if key == "span" else PAST + panels("span")
    return timing.f.generate(SEEDS[key], known)


def masks(group):
    """Bit 0 controls 25–31, bits 1 and 2 partition −3, bit 3 controls −2."""
    check(group in (0, 1, 2), "group")
    blocked = {}
    for name in (*CELLS, *REPAIRS):
        bits, cut = REPAIRS.get(name, (name, None))
        if group == 0:
            sites = (-3, -2) if bits[0] == "0" else ()
        elif cut is not None:
            sites = (cut,)
        else:
            sites = tuple(
                site for site, bit in ((-3, group), (-2, 3)) if bits[bit] == "0"
            )
        if sites:
            blocked[name] = sites
    return blocked


def specification(key):
    return {
        "parent": lab_plan.digest(last.specification("windows")),
        "groups": GROUPS[key],
        "key": key,
        "seeds": SEEDS[key],
        "samples": panels(key),
        "arms": ARMS,
        "replays": REPLAYS,
        "early": tuple(range(25, 32)),
        "split": WINDOWS[key],
        "closed": [masks(i) for i in range(3)],
        "repairs": REPAIRS,
        "source": "Reuse the original 24.3 sender, post19 background, first-only and four displacement/rotation controls. At layer 24 exit initialize all sixteen cells and four repair paths from the same paired signal. Preserve original and undo. Keep every nonfinal state of the paired histories, without overwriting it again.",
        "read": "Four binary switches, in order: both rows at 25-31, row -3 at the first set of layers, row -3 at the second set, row -2 at 32-39. For a zero, pass the earlier rows from the contemporaneous first-only condition to the attention module. Only substitute the last token's attention output, with no edits of its current query. The sender can reach -2 through other positions in the network. No intervention in weights or feed-forward computation.",
        "repair": "On each early background re-evaluate the last read with -3 or -2 alone blocked in every layer 32-39. Save the norm of this local change then restore the corresponding open output before residual addition. Compare to the same early background after each layer. Require nonzero local damage in each subset for all lists for each repair. Check 0000 matches first at the final position after every reader and all four repairs reproduce their own open logits. All contexts that have seen identical switches must have exactly matching states.",
        "tests": "Within each phase 256 paired tests per panel, 0.025/512. Use two directions, A/B, strict first vocabulary wins and strongest rival margins, four positive strata, exact discrete and two continuous tails. Both native directions and source criteria of 292 required. No filtering of original misses. Report each phase and wording separately. No equality claim based on a negative result.",
        "claims": "On each early background require joint rows over neither. For each row require both adding to empty and dropping from both. Test -3 vs -2 directly. For a claim of selective transmission by -3 also require -3 superiority and replication on both early backgrounds. For a subset to carry that route, require both solo gain and removal loss for that subset within each stated -2 and early setting. Interpret joint route claims only after both panels agree. No original processing necessity claim.",
    }


class Study(last.Study):
    ARMS = ARMS
    I = I

    def __init__(self, key):
        self.key = key
        self.PLAN = specification(key)
        self.GROUPS = GROUPS[key]
        self.REPLAYS = REPLAYS
        self.FINAL_ONLY = ("0000",)
        self.steps = {
            i: g for g, w in enumerate((self.PLAN["early"], *WINDOWS[key])) for i in w
        }
        self.HOOKS = 1 + len(self.steps)
        self.RECOVERY = 15


def terms(data):
    out = {}
    for l, x in data.items():
        for t in range(2):
            for m, k in timing.METRICS.items():

                def val(tag, x=x, t=t, k=k):
                    return x[tag][k][:, t]

                def add(name, v, threshold=0, l=l, t=t, m=m):
                    out[f"{l}.{name}.{t}.{m}"] = (v, threshold)

                add("anchor", val("post27"), 0.5 if m == "wins" else 0)
                add(
                    "control",
                    val("post27")
                    - np.maximum.reduce(
                        [val(s) for s in ("clean", "rot+", "rot-", "post19")]
                    ),
                )
                add("second", val("1111") - val("first"))
                add(
                    "specific",
                    val("1111")
                    - np.maximum.reduce(
                        [val(s) for s in ("prev", "next", "plus", "minus")]
                    ),
                )
                for e in "01":
                    none, sender, middle, both = [
                        val(e + s) for s in ("000", "110", "001", "111")
                    ]
                    for name, d in [
                        ("joint", both - none),
                        ("sender.add", sender - none),
                        ("sender.drop", both - middle),
                        ("middle.add", middle - none),
                        ("middle.drop", both - sender),
                        ("prefer", sender - middle),
                    ]:
                        add(name + "." + e, d)
                    for b in "01":
                        n, a, c, q = [val(e + z + b) for z in ("00", "10", "01", "11")]
                        for name, d in [
                            ("a.add", a - n),
                            ("a.drop", q - c),
                            ("b.add", c - n),
                            ("b.drop", q - a),
                        ]:
                            add(name + "." + e + b, d)
    check(len(out) == FAMILY // 2, "planned contrasts")
    return out


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, meta = Study(sys.argv[1]).prepare(
            preflight.check_tokenizer(Path(sys.argv[2]))
        )
    print(json.dumps(meta, indent=2, ensure_ascii=False))
