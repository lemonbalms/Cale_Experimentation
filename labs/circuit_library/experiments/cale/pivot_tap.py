"""310/311. Test the one-step filter coefficient as a physical mediator."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_norm as previous

rank = previous.p.previous
LINEAR = previous.p.LINEAR
SEEDS = (281267, 281297)
GROUPS = ("310", "311")
PAST = previous.PAST + previous.Study().panels()
FAMILY = 384
ZERO = ("lag0", "lag1", "lag2", "lag3")
MATCHED = ("shift0", "shift2", "rotate")
EDITS = (*ZERO, *MATCHED, "restore")
BACKGROUNDS = rank.BACKGROUNDS
REF = rank.REF
OPTIONS = tuple(f"{edit}.{tag}" for edit in EDITS for tag in BACKGROUNDS)


def layout():
    extra = iter(OPTIONS)
    return tuple(REF[i] if i in REF else next(extra) for i in range(32))


ARMS = layout()
I = {t: i for i, t in enumerate(ARMS)}
REPLAYS = tuple(("restore." + tag, tag) for tag in BACKGROUNDS)


def plan():
    return {
        "parent": lab_plan.digest(previous.plan()),
        "key": "tap",
        "groups": GROUPS,
        "seeds": SEEDS,
        "samples": rank.p.timing.f.generate(SEEDS, PAST),
        "layers": LINEAR,
        "arms": ARMS,
        "replays": REPLAYS,
        "hypothesis": "The at3 to -2 effect in 306 and 307 suggests a one-token lag. Before reading held-out outputs, predict selective losses from deleting the V filter at that lag in layers 32-34 and 36-38. Do not infer selective behavior from the algebraic filter identity.",
        "edits": "After 31 copy each of clean, first and pair histories. At all subsequent linear layers apply one BF16 physical convolution per arm at all positions. Remove exactly one of the four lags from the V rows of the depthwise kernel, keeping all Q/K weights, projections and gates intact. In three matched controls add the lag-one deletion delta at lag zero or two instead, or rotate the same delta 90 degrees in V channel pairs at lag one. Check actual change norms within 3 percent and absolute cosine below .03. Weight-norm match does not imply output match.",
        "checks": "Restore the deleted lag-one slice alone from the original checkpoint in a fresh filter copy. Require exact weight digest, all subsequent states, all first-step records. Keep all other paths unchanged. Audit postactivation changes vs unedited weights on the same evolving inputs, actual nonzero changes on every background per item in some layer. On fixed first-only and clean inputs, also test a single-site prefilter V change at -3 using paired V or opposite clean V. Verify zero response exactly at -2 with lag1 deleted and baseline recovered with that slice restored. Report baseline response separately. This diagnostic does not enter the trajectory.",
        "tests": "Both native gates. For induced claims use 304 source criteria including absolute post27, pair over first and pair over strongest of the four source controls. For clean correct, first opposite, pair opposite and pair-minus-first opposite, compare unedited vs lag1 deleted, also each other lag deleted vs lag1 and worst per-item matched control vs lag1. 23 comparisons per wording, direction and metric, 184 per panel. Use family 384 for two panels, one-sided .025/384, exact discrete and two 1.2M continuous tails, four positive strata. Include all items.",
        "claims": "Both metrics, interventions, recovery and independent replication required. Report absolute loss, controls and other lags separately. Selectivity requires all five tests per base. A selective induced signal requires both pair and pair-minus-first. Natural correctness judged independently of source. No inference of sole storage, general intelligence or sufficiency.",
    }


class Study(rank.Study):
    ARMS = ARMS
    I = I

    def __init__(self):
        super().__init__()
        self.PLAN = plan()
        self.key = self.PLAN["key"]
        self.GROUPS = GROUPS
        self.REPLAYS = REPLAYS


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, meta = Study().prepare(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(meta, indent=2, ensure_ascii=False))
