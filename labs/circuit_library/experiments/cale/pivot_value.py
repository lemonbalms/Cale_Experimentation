"""300/301. Partition V at -3 by reader type and by its post-convolution destination."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import lab_plan, pivot_content, preflight

p = pivot_content.p
GROUPS = ("300", "301")
SEEDS = (281047, 281063)
PAST = pivot_content.PAST + pivot_content.Study().panels()
REPAIRS = {f"repair.{e}.{k}": e + "111" for e in "01" for k in ("history", "final")}
ARMS = (*p.ARMS[:28], *REPAIRS)
REPLAYS = (*p.REPLAYS[:2], *REPAIRS.items())
FAMILY = 640


def plan():
    parent = pivot_content.plan()
    return {
        "parent": lab_plan.digest(parent),
        "key": "vsplit",
        "groups": GROUPS,
        "seeds": SEEDS,
        "samples": p.timing.f.generate(SEEDS, PAST),
        "arms": ARMS,
        "replays": REPLAYS,
        "early": tuple(range(25, 32)),
        "split": p.WINDOWS["kind"],
        "source": parent["source"],
        "switches": [
            "Background. Read both changed positions at 25-31, non-V of -3 and all of -2 at 32-39. 0 uses current first-only rows. Never overwrite any nonfinal state or the current last input.",
            "Indexed attention at 35/39. Use paired V at -3 instead of first-only V.",
            "Linear readers at 32-34 and 36-38. Pass the effect of changing -3 V on post-convolution values at -3 and -2 only. This reaches the final read via earlier updates.",
            "Same linear readers. Independently pass the effect of changing -3 V on the final post-convolution value. This includes the current update.",
        ],
        "checks": "No other projected inputs may change when flipping V. Compare two convolutions on the same branch input with opposite -3 V only. Check exact endpoints against ordinary attention with the same background, complete key coverage on indexed reads and first-only final trajectory for 0000. On both backgrounds, measure output damage with one post-convolution route closed (on indexed layers close indexed V for both probes), restore its V input in a separate forward and require all subsequent states and saved scores to match e111. Every probe must cause local damage on at least one indexed and one linear layer for every item. Retain both source displacements and both rotations.",
        "tests": "For each panel, wording, direction, strict vocabulary win and strongest rival margin, retain the four source comparisons in pivot_route. At each background check all V over none, solo gain and removal loss for indexed and for joint linear V, and linear-only over indexed-only. Within each background and indexed setting test solo gain and removal loss of history and of final, and both directions of their direct difference. 320 one-sided contrasts per panel. Exact discrete, two 1.2M continuous stratified draws, four positive strata, threshold .025/640 for these two panels.",
        "claims": "Require the two-direction native gate and source on both metrics in each panel. Require all V over none, solo and drop for a branch, and both panels at the stated background. History/final also require the parent linear effect. A direct advantage requires the corresponding branch and explicit comparison. No claim from pooled results or equivalence from failures. Background bundles early and other late reads. No native necessity or parameter claim.",
    }


class Study(p.Study):
    ARMS = ARMS

    def __init__(self):
        super().__init__("kind")
        self.I = {tag: i for i, tag in enumerate(ARMS)}
        self.PLAN = plan()
        self.GROUPS = GROUPS
        self.key = self.PLAN["key"]
        self.REPLAYS = REPLAYS


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, meta = Study().prepare(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(meta, indent=2, ensure_ascii=False))
