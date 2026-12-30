"""Factor the context-dependent response to the same four head signals."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_kernel as prev

ROOT, PRIOR, AXES = prev.ROOT, prev.PRIOR, prev.AXES
PANELS, FRAMES = prev.PANELS, prev.FRAMES
SEED = 285251
FAMILY = 4096
BITS = (1, 2, 4, 8)
SOURCES = ("heads", "residual", "gain", "prefix")
CONTROLS = SOURCES[:3]
MIX = tuple(str(i) for i in range(8)) + tuple(
    k + "_" + q for k in CONTROLS for q in ("plus", "minus")
)
CORNERS = ("x", "y", "z", "w")
FLIP = {"x": "y", "y": "x", "z": "w", "w": "z"}


def label(mask, corner):
    if str(mask) == "0" and corner in ("x", "y"):
        return "native." + ("clean" if corner == "x" else "swap")
    return f"{mask}.{corner}"


ARMS = tuple(label(k, c) for k in MIX for c in CORNERS)
STRICT = tuple(label(k, "x") for k in (1, 2, 4, 7))
PLAN = {
    "version": 412,
    "seed": SEED,
    "prior": PRIOR,
    "axes": AXES,
    "panels": PANELS,
    "frames": FRAMES,
    "arms": ARMS,
    "sources": SOURCES,
    "family": FAMILY,
    "strict": STRICT,
    "question": "What carries the dependence on the recipient seen in 408-409? Use disjoint stems, both questions and all three letter pairs. Four fixed head 5 signals x,y (native and peer), z,w (core-only and gate-only exchanges) are verified reciprocal. Never rederive a signal from the changed background.",
    "contexts": "At last position of layer 38 mix three independent edges between paired lists: bit 1 switches the other 31 heads before out_proj, bit 2 the unmodified hyper-input addend after attention, bit 4 the four injection gains after sigmoid. Prefix entering layer 39 stays at recipient. Verify layer 38 with all edges and y gives exact peer tail, and similarly for mixed heads. Reverse and check native states and output. Bit 8 switches layer 39 prefix. Rather than count paired rows twice, obtain this contrast by exchanging recipients and complementing all bits. Explicitly rerun the fourth bit alone at layer 39 for all four signals and verify the complement identity against actual outputs.",
    "metric": "For fixed left-minus-right logits, I = F(z)+F(w)-F(x)-F(y). R(mask)=(I_left - I_right)/2 and R(complement)=-R(mask). The 16-corner set function D(mask)=(R(0)-R(mask))/2 goes from zero to R(0). D(single) is the reduction in R when the edge is tied to a common donor in both recipients and averaged over the two donors. Compute Shapley allocations of R(0) over all orders. These allocations include interactions. Require R(0)>0, D(single)>0, phi>0, and for 1/2/4 D(single) above both actual dose matched signed rotations. Test phi larger than each other phi separately and |R(0)-D(single)|<.2 R(0) with D(single)>.8 R(0). No matched claim for prefix or comparison if controls fail. Record failures, including any zero gain deltas. No identification of a unique physical circuit by attribution.",
    "repeat": "Full-vocabulary scores use native precision. Also multiply final head input by the two stored vocabulary rows in float64 and repeat the contrasts. This isolates final projection rounding only. Require both evaluations for each robust effect, plus separate +/-0.05 equivalence checks for 8 observed R and 4 allocations. Earlier calculations keep native precision. Controls rotate within each of 31 heads, the 8192 residual coordinates or four gain coordinates after rounding. Use 410 pooled checks for both endpoints, cues and both prompt wordings per verb.",
    "tests": "For last and last minus first use same ordered ending logits. Per metric and precision test R(0), then single, phi, three dominance signs, retained, two bounds per edge, plus six rotations (39). And per metric 24 precision equivalence tails. 12 cells x 2 metrics x 102 tests plus paired actual-correct sign tests on four prespecified native-signal contexts, both directions and both cues, 24 endpoints x 16. 2832 one-sided tests, .025/4096, same blocked 96 and 1.2M twice as 410. Original eligibility for both cues, endpoints and both wordings per verb. All four phrases required per panel. Never infer a zero effect from a failed test.",
}


@lru_cache(maxsize=1)
def pairs():
    a = prev.prev
    return a.source.generate(SEED, (a.source, a.prev.prev, a.prev, a, prev))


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
