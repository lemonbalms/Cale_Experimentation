"""312/313. Restore or remove exactly one temporal edge per selected layer."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_tap as previous

rank = previous.rank
LINEAR = previous.LINEAR
SEEDS = (281339, 281357)
GROUPS = ("312", "313")
PAST = previous.PAST + previous.Study().panels()
FAMILY = 384
EDITS = (
    "global",
    "cut",
    "rescue",
    "cut_move",
    "cut_rotate",
    "rescue_move",
    "rescue_rotate",
    "restore",
)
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
        "key": "splice",
        "groups": GROUPS,
        "seeds": SEEDS,
        "samples": rank.p.timing.f.generate(SEEDS, PAST),
        "layers": LINEAR,
        "arms": ARMS,
        "replays": REPLAYS,
        "question": "Does one lag-one use from -3 into -2 matter for the original task or a sender-induced change? Test a role for this use conditional on other uses, versus distributed damage or bypass.",
        "prediction": "In the clean context predict selective loss on deletion and gain on reinstatement. Also test both signatures on the right-to-left induced pair and its increment over first. Keep either side and context separate.",
        "edits": "Start clean, first and pair at exit 31. On each current input, run unmodified and lag-one-deleted V filters with real nonlinear activation. For cut substitute the deleted result only at -2. For rescue use the deleted filter everywhere except -2 from the checkpoint. Preserve QK, all other weights and allow all downstream states to evolve. Global deletion is a reference. Re-evaluate a separate repaired trajectory at every layer by cutting at -2 then restoring only that position with the lag coefficient reloaded from the checkpoint. Require exact state, response and first-decision parity.",
        "controls": "Move the same kind of cut or rescue to the -4 to -3 edge, scaling that local postactivation change. Alternatively rotate the target difference 90 degrees in adjacent channel pairs at -2. Match each against the corresponding active trajectory per layer, list, side and background, not across lists. Use the closest of 3 radial refinements on actual BF16 outputs, never answer labels. Require all norms positive, |ratio-1|<=.03, |rotation cosine|<.03, including actual perturbations at every layer. Match V after activation, not subsequent gated writes.",
        "tests": "Both native directions, 310 source tests for induced claims. For clean original, first opposite, pair opposite and paired pair-minus-first, test (i) reference minus cut, (ii) worse of cut controls minus cut, (iii) rescue minus global, (iv) rescue minus better rescue control, (v) reference minus global. Compute differences within list before taking extrema. 23 tests times 2 templates x 2 directions x 2 metrics per cohort. Compare strict wins and strongest-rival margins, all four strata positive, one-sided .025/384, exact discrete and two 1.2M stratified continuous draws. All lists.",
        "claims": "Report control-specific necessity and rescue separately. Their conjunction with global damage supports selective recovery after global loss. Induced claim needs pair and difference. Require all physical audits, replay, dose for corresponding tests and independent replication. No evidence of equivalence from failed effects; assess the current-token path separately.",
    }


class Study(previous.Study):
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
