"""302/303. Test the same value location on induced and clean trajectories."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import lab_plan, pivot_value, preflight

p = pivot_value.p
GROUPS = ("302", "303")
SEEDS = (281081, 281117)
PAST = pivot_value.PAST + pivot_value.Study().panels()
CONTROLS = ("prev", "next", "plus", "minus")
ARMS = (
    *p.ARMS[:6],
    "blocked",
    "post27",
    "first",
    "pair",
    "solo",
    *p.ARMS[11:15],
    *("open." + k for k in CONTROLS),
    "open.restore",
    "native.swap",
    *("native." + k for k in CONTROLS),
    "native.restore",
    *("solo." + k for k in CONTROLS),
    "solo.restore",
    "native.mean",
)
I = {t: i for i, t in enumerate(ARMS)}
REPLAYS = (
    ("undo", "clean"),
    ("open.restore", "pair"),
    ("native.restore", "clean"),
    ("solo.restore", "first"),
)
LINEAR = p.WINDOWS["kind"][1]
FAMILY = 256


def plan():
    return {
        "parent": lab_plan.digest(pivot_value.plan()),
        "key": "vcontrol",
        "groups": GROUPS,
        "seeds": SEEDS,
        "samples": p.timing.f.generate(SEEDS, PAST),
        "arms": ARMS,
        "replays": REPLAYS,
        "source": pivot_value.plan()["source"],
        "linear": LINEAR,
        "paths": "Alter only the pre-convolution V used to compute the last attention output. Six late linear readers. Open retains every other path. Remove the -3 delta from first to pair; compare adding it back with moving that same delta one token either way or rotating it +/-90 degrees. Solo closes both earlier rows to the final read at layers 25-39 except this V delta and uses the same four controls. Native uses the original unedited trajectory. Swap -3 V between opposite instructions or move/rotate the same change at clean inputs. Include the native midpoint between instructions. Leave all nonfinal histories intact.",
        "checks": "Controls within 3 percent of each signal norm after BF16, absolute cosine below .03 for rotations. Require nonzero local damage at some linear layer per probe and item before reassembling V and re-running the module. Recover open, native and first reference states exactly (last token for solo) and all first-step records. Check control isolation, unpadded index sets and coverage.",
        "tests": "Within each panel, prompt, direction and metric, retain the four source criteria. Open must beat blocked and best of four moved/rotated alternatives. Solo must beat first and the best of its four alternatives. Native swap: loss vs clean and vs least accurate of the four matched controls, gain in opposite choice over clean and over best control. Native midpoint: loss vs clean. 13 contrasts x 8 =104 tests per panel, family size 256, one sided .025/256, same stratified exact and two 1.2M draws. Keep all errors. Report each panel and both wordings.",
        "claims": "Gate both original directions. Require intact geometry, recovery and paired metrics in each panel. Induced claims require source. Native independent of induced. Native direction-specific evidence needs both original loss and opposite gain vs controls. No conclusion of absence from failures.",
        "calibration": "For future weight tests compute two input directions at the V projection of each of the six late readers using all 384 prompt-list pairs, regardless of outputs. Average signed pair-minus-first deltas (right-to-left minus left-to-right, divided by two) and clean left minus clean right. Keep only local sums in float64 in job order, independent of subsequent evaluation lists. Never export vectors.",
    }


class Study(p.Study):
    ARMS = ARMS
    I = I

    def __init__(self):
        super().__init__("kind")
        self.PLAN = plan()
        self.key = self.PLAN["key"]
        self.GROUPS = GROUPS
        self.REPLAYS = REPLAYS
        self.FINAL_ONLY = ("solo.restore",)


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, meta = Study().prepare(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(meta, indent=2, ensure_ascii=False))
