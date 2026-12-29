"""304/305. Intervene on the physical V map with directions from independent runs."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_vcontrol as ctl

p = ctl.p
SEEDS = (281137, 281153)
GROUPS = ("304", "305")
PAST = ctl.PAST + ctl.Study().panels()
AXES = ("induced", "original")
BACKGROUNDS = ("clean", "first", "pair")
EDITS = ("remove", "plus", "minus", "restore")
REF = {i: ctl.ARMS[i] for i in (0, 7, 8, 9, 11, 12, 13, 14)}
OPTIONS = tuple(
    f"{axis}.{edit}.{tag}" for axis in AXES for edit in EDITS for tag in BACKGROUNDS
)


def layout():
    keys = iter(OPTIONS)
    return tuple(REF[i] if i in REF else next(keys) for i in range(32))


ARMS = layout()
I = {k: i for i, k in enumerate(ARMS)}
REPLAYS = tuple((f"{axis}.restore.{tag}", tag) for axis in AXES for tag in BACKGROUNDS)
FAMILY = 320


def plan():
    return {
        "parent": lab_plan.digest(ctl.plan()),
        "key": "vrank",
        "seeds": SEEDS,
        "groups": GROUPS,
        "samples": p.timing.f.generate(SEEDS, PAST),
        "arms": ARMS,
        "replays": REPLAYS,
        "layers": ctl.LINEAR,
        "axes": AXES,
        "calibration": ctl.plan()["calibration"],
        "parameters": "Independently unit normalize each layer's two float64 input sums from three jobs, combined in job order. For each direction u form W - (Wu)u^T from that layer's full V output rows. For controls add or subtract (Wu)v^T with v a fixed pairwise 90 degree rotation of u. Use BF16 edited weights in the actual projections at every position in each of six layers. Equal nominal Frobenius changes, separate control for activation effects. Keep all Q,K rows, MLP and other layers intact. Branches diverge after layer 31. Checkpoint stays unchanged.",
        "audit": "Save checkpoint, axis and variant digests, relative edit norms, cosines, residual action along u and actual output perturbations. Require matched edits within 3%, absolute edit cosine below 0.03, retained action under deletion below 3% and under rotations within 3% of original (vector error). Require actual changed projected values at -3 for all lists at some layer on each arm, unedited controls, exact weight reload, matching reprojected rows and downstream states and first outputs.",
        "tests": "Native gate for both directions. For each prompt, direction, strict wins and strongest rival gaps: post27 absolute; pair over first and over the four source displacement/rotation controls; for both axes in clean, first, pair, check deletion loss vs original and against the smaller control score (clean uses correct target, first and pair use opposite); for each axis also check reduction of the paired pair-minus-first difference vs original and against the smaller control difference. 19 x 8 tests per panel, one sided family .025/320, same four strata, exact discrete and two 1.2M continuous draws. Report both panels separately.",
        "claims": "Native loss requires both comparisons, metrics, audit, original gate and replication. Induced signal claim additionally requires all three source checks and both difference comparisons and loss on pair. First-only loss is reported separately. No claim of unique storage, single-site sufficiency, or equivalence after failed tests. The edited weights apply to all tokens and propagate all subsequent state changes.",
    }


class Study(p.Study):
    ARMS = ARMS
    I = I

    def __init__(self):
        super().__init__("kind")
        self.PLAN = plan()
        self.GROUPS = GROUPS
        self.key = self.PLAN["key"]
        self.REPLAYS = REPLAYS
        self.FINAL_ONLY = ()
        self.steps = {k: 1 for k in ctl.LINEAR}
        self.HOOKS = 1 + len(self.steps)
        self.RECOVERY = 8


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, meta = Study().prepare(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(meta, indent=2, ensure_ascii=False))
