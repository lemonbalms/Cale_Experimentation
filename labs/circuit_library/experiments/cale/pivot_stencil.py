"""Independent pre/post convolution swaps on the layer 38 value route."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_arrow as source
from experiments.cale import pivot_deposit as prev

ROOT, PRIOR, AXES = prev.ROOT, prev.PRIOR, prev.AXES
PANELS, FRAMES = prev.PANELS, prev.FRAMES
SEED = 285031
FAMILY = 10240
ALL = tuple(range(55, 64))
STAGES = ("pre", "post")
GROUPS = {
    **{str(i): (i,) for i in (58, 60, 61, 63)},
    "pair": (61, 63),
    "tail": (60, 61, 62, 63),
}
BLOCKS = {
    side + "." + key: positions for side in STAGES for key, positions in GROUPS.items()
}
CONTROLS = tuple(s + ".all" for s in STAGES) + tuple(BLOCKS)
ARMS = (
    "native.clean",
    "native.swap",
    "all",
    *(k + "." + s for k in CONTROLS for s in ("plus", "minus")),
    *(k + "." + s for k in BLOCKS for s in ("only", "omit")),
)
PLAN = {
    "version": 410,
    "prior": PRIOR,
    "axes": AXES,
    "seed": SEED,
    "panels": PANELS,
    "frames": FRAMES,
    "blocks": BLOCKS,
    "family": FAMILY,
    "arms": ARMS,
    "question": "On fresh pairs after 409, does the pair of value positions 61 and 63 carry the value exchange effect? Compare with the last four positions, and distinguish post-convolution from the underlying inputs. Is the effect at 61 different from the same token at 58?",
    "site": "Only the 38th zero-based layer value head 5 feeds the last slot of the gated norm and that output projection edge. Keep Q, K, decay, beta, gate, other heads and other output positions fixed. Swap head 5 values at the indicated positions or all except those positions, before and after the causal depthwise convolution. Recompute with the native four-tap operator and scan. Check full pre gives exactly full post, common prefix through 54, unchanged outside causal support, and restoration of the clean path, including the downstream repeat. Save signed changes along frozen 403 direction, descriptive only. No original text is changed by a swap.",
    "controls": "For each stage at all and at each block rotate actual input displacement in both senses by 90 degrees in abs-matched coordinate pairs within each token. Require after rounding positive length and absolute cosine and length ratio error <=.05 per 32-pair worker, ending and frame. Report individual misses and zeros. Require matching all and block controls and eligible original on both questions and both wordings per verb. Original strict wins per ending >=80/96 and >=17/24 each of four blocks with positive block mean lead. Endpoints, first/last and repeated phrasings share stems.",
    "tests": "For last loss on ordered recipient vs peer logits and last minus first loss with same labels use 105 contrasts each. Test all >0 and greater than both rotations at each stage. For each block test only >0, all minus omit >0, only greater than both rotations. Relative retention additionally needs only >.8 all and |omit| <.2 all. Per stage test 61 over 58 for only and drop, pair over each constitutive single, tail over pair, both signs pair minus singles. Test both signs pre pair minus post pair. Each comparison between blocks requires contributing blocks with the same controls and eligibility, but no positive-effect requirement on a comparator. No equivalence inferred from missing a superiority cutoff. Report strongest rival lead descriptively.",
    "threshold": "96 new pairs per panel. Both seeds of 1.2M stratified draws and every 24-stem block mean positive for each claim on both metrics. Strict wins vs native both signs at both cues for all nonnative arms. Use .025/10240 for each continuous lower bound and exact sign tail. 24 cells times (210 continuous + 216 exact) = 10224. Eight cells required per panel-wide conclusion. No exclusions. No inference on which input feeds a specific output from comparing the two stages alone.",
}


@lru_cache(maxsize=1)
def pairs():
    return source.generate(SEED, (source, prev.prev, prev))


@lru_cache(maxsize=1)
def spec():
    past = prev.spec()
    return {
        "plan": lab_plan.digest(PLAN),
        "index": past["index"],
        "prior": past,
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
