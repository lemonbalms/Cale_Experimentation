"""Freeze a three-source decomposition of the gated delta rule and nine value positions."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_inlet as prev

ROOT = prev.ROOT
SEED = 284489
PRIOR = prev.PRIOR
AXES = prev.AXES
PANELS, FRAMES = prev.PANELS, prev.FRAMES
FAMILY = 8192
POSITIONS = tuple(range(55, 64))
ARMS = (
    "native.clean",
    "native.swap",
    "gate",
    *[str(i) for i in range(1, 8)],
    "turn_plus",
    "turn_minus",
    *[
        str(i) + "." + kind
        for i in POSITIONS
        for kind in ("single", "omit", "plus", "minus")
    ],
)
PLAN = {
    "prior": PRIOR,
    "axes": AXES,
    "seed": SEED,
    "panels": PANELS,
    "frames": FRAMES,
    "arms": ARMS,
    "family": FAMILY,
    "design": "Before inspecting the 408 scores, specify fresh 96 pairs per BD JE AC on the same prompts and both cues. Does the signal originate in the final query (Q), the sequence of keys with decay and write strength (K), or the sequence of values (V)? Is there a single position making a large causal contribution?",
    "mechanism": "At the input of the native gated delta rule capture Q,K,V,g,beta in layer 38. The final value head 5 uses query/key head 2. Exchange final query (bit 1), all keys with log decay and write strength (bit 2), and all values (bit 4) in a full factorial. Read only the last position and head 5 and run the original gated norm with recipient gate. Other positions and heads remain recipient. Grouped Q/K features can touch a sibling before selecting that edge. Check core and gate together reproduce exact peer head and reverse to original. Include gate-only, full exchange and restoration. Verify all raw inputs through token 54 are identical for both endings and the fully swapped state and last query give the peer core. Recompute downstream with native weights. No inference about earlier layers.",
    "value": "Against all V exchanged, test one V exchange at each token from differing letter 55 through 63, and all V except that position. Hold all other scan inputs at native. Compare full V and each single to both signed equal-length rotations of realized V displacement paired by absolute native coordinate as in 407. Per worker and endpoint aggregate length-ratio error and absolute cosine at most .05, positive length, all conditions per verb required. Also report individual zeros and misses. Require nonzero aggregate for matched claims. No directional control claim on Q or K or on omission alone.",
    "metrics": "Use both paired logit loss at last and last minus first loss on the same ordered letters. Counterfactual = native minus transferred. For both metrics test positive effects for scan 7, values alone and scan 7 minus scan 3. Test the three Shapley contributions over all six orders vs zero and V against Q and K. Test V against both signs, V>.8 of 7 and |3|<.2 of 7. For each single require positive, greater than both rotations, and reduction when omitted from V. Additionally require single>.8 of V and |omitted|<.2 of V for a dominant site. Test V loss greater than corresponding JE and AC by draw index. Report signed B-D displacements, strongest rival margins and gate-only score changes descriptively. Test paired exact win differences in both directions on first and last for all arms vs native.",
    "gates": "All eight BD endpoints and wordings required for each uniform claim. As 407 require native baseline of 80/96 or higher plus at least 17 per block and positive mean lead, separately by endpoint, both wordings and cues. Four positive 24-pair means and two 1.2M stratified bootstrap lower bounds at .025/8192 for every continuous contrast, same cutoff for each sign tail. 8192 one-sided tests. Preserve misses. Do not treat ability to move a score as necessary for top choice.",
}


@lru_cache(maxsize=1)
def pairs():
    return prev.prev.generate(SEED, (prev.prev, prev))


def spec():
    prior = prev.spec()
    return {
        "plan": lab_plan.digest(PLAN),
        "index": prior["index"],
        "prior": prior,
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
