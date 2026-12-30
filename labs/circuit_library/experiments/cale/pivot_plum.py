"""Preregister four-stream exchanges and serial additivity interventions."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_olive as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES = old.ROOT, old.PRIOR, old.FRAMES
ARMS, FULL, NATIVE = old.ARMS, old.FULL, old.NATIVE
SEED = 603876
FAMILY = 131072
PANELS = ("AC1", "AC2", "BD1", "BD2")
BD = [223, 116, 507, 377, 344, 418, 180, 274]
GROUPS = ("one", "rest")
METRICS = ("pair", "fixed", "margin", "win")
SINGLES = (1, 2, 4, 8)
CUTS = (
    "low",
    "silu",
    "pre",
    "gate",
    "feature",
    "linear",
    "activated",
    "product",
    "shared",
    "state",
    "mixed",
)
STAGES = ("input", "normal", *CUTS)
ARMS_EXTRA = ("content", "weights", "act", "up")
MASKS = tuple("m" + str(i) for i in range(1, 16))
PATHS = (*MASKS, *ARMS_EXTRA)
NULLS = old.NULLS
PLAN = {
    "index": 497,
    "panels": PANELS,
    "frames": FRAMES,
    "groups": GROUPS,
    "AC": old.AC,
    "BD": BD,
    "paths": PATHS,
    "cuts": CUTS,
    "seed": SEED,
    "family": FAMILY,
    "metrics": METRICS,
    "497": "Two fresh panels of 96 AC and two of 96 BD. No prior unordered prefix of five, full set of six or middle four. Exclude A-D from the first five throughout. Allow an old unordered suffix of five and disclose counts. Require all three kinds of set and suffix disjoint within these panels. Use the first channel and remaining seven separately from 493 for each letter pair. No screening. Test shared products on the final token only.",
    "498": "Hold host attention and MLP factors fixed except the selected product. Switch each subset of layer 39 input streams 0-3 to the peer, verify involution, original outputs, true joint products, peer and undo. Decompose all-four input into changed normalized content alone and changed sigmoid mixing weights alone. Exchange only the SiLU or only the up operand too. Track Euclidean departure from the sum of singleton changes at each boundary, including before and after group RMS. Independently repeat through the product with FP64 arithmetic starting from actual post-attention inputs. Report geometry without assigning causal credit to norm alone.",
    "499": "On the joint branch at one boundary at a time, substitute the native value plus the four single changes (float64 accumulation, then BF16). Propagate all subsequent operations and compare against the untouched joint branch. Low is the scaled down projection. Gate is the sigmoid mixer coefficient. Until feature, keep the parallel normalized content at joint. Linear and activated each include both operands. Continue with subset product, projected shared output, final hidden state and decoder mixer. Adjacent changes telescope up to the final linear decoder residual for fixed contrasts. Measure actual winning competitor and the highest non-target token frozen at the original prompt, even on errors. Contrast shift between these two margins and report as descriptive only.",
    "500": "For paths score native minus edited, with both rotations from the edited state to native. For additive cuts score corrected minus joint with rotations from joint, at 8192 before final mixer or 2048 after it for mixed. For excess compare all-four restoration minus the sum of the four single restorations and form both corresponding rotated differences. Also test adjacent cut contributions against zero as diagnostics only. Eligibility and grouped geometry gates as in 493. Exact one-sided sign tests, both signs, zero and both absolute rotations where specified, positive net within each 24-stem block and p<.025/131072. Each claim requires all four wordings and both independent panels for that letter and cue. Paired 10000-draw descriptive bootstrap over lists. 32 frames x 2 letters x 2 groups x 4 metrics x 2 signs x ((19 paths + 11 cuts + excess) x 3 + 11 adjacent) = 106496 tails. Never infer necessity from a null or locate the first interaction by threshold crossing alone.",
}


def columns(i):
    ids = old.AC if i < 16 else BD
    return {"one": ids[:1], "rest": ids[1:]}


def history():
    seen = old.history()
    for pair in old.pairs():
        check(old.old.remember(seen, pair), "493 overlap")
    return seen


@lru_cache(maxsize=1)
def pairs():
    five, six, middle = history()
    letters = "EFGHIJKLMNOPQRSTUVWXYZ"
    pool = list(itertools.combinations(letters, 4))
    rng = random.Random(SEED)
    rng.shuffle(pool)
    rows = [[] for _ in PANELS]
    local = set()
    for group in pool:
        m = frozenset(group)
        if m in middle:
            continue
        options = rng.sample(letters, len(letters))
        for j in sorted(rng.sample(range(4), 4), key=lambda k: len(rows[k])):
            if len(rows[j]) == 96:
                continue
            label = PANELS[j][:2]
            suffix = {m | {c} for c in label}
            if not suffix.isdisjoint(local):
                continue
            for first in options:
                prefix = m | {first}
                if first in m or prefix in five or prefix in local:
                    continue
                full = {prefix | {c} for c in label}
                if not full.isdisjoint(six):
                    continue
                stem = first + "".join(rng.sample(group, 4))
                rows[j].append([stem + c for c in rng.sample(label, 2)])
                six.update(full)
                local.update(suffix | {prefix})
                middle.add(m)
                break
            else:
                continue
            break
        if all(len(group) == 96 for group in rows):
            break
    check(all(len(group) == 96 for group in rows), f"panels {list(map(len, rows))}")
    return list(itertools.chain.from_iterable(rows))


@lru_cache(maxsize=1)
def spec():
    ref = old.spec()
    check(
        ref == json.loads((ROOT / "pivot-olive-inputs.json").read_bytes()),
        "493 reference",
    )
    return {
        "index": ref["index"],
        "block": 0,
        "previous": lab_plan.digest(ref),
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
