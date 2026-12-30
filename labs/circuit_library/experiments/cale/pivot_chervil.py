"""Cross host-anchored product responses and test one frozen contextual readout."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_caper as old
from experiments.cale import pivot_corners as prompts
from experiments.cale.causal_stats import check

ROOT = old.ROOT
SEED = 778585
FAMILY = 131072
GROUPS = old.GROUPS
GROUPING = old.GROUPING
CODES = tuple(k for pair in GROUPING for k in pair)
LABELS = old.LABELS
LETTERS = old.LETTERS
FIELDS = old.FIELDS
CELLS = (
    "HH",
    "OH",
    "HO",
    "OO",
    "HZ",
    "ZH",
    "OZ",
    "ZO",
    "abs",
    "base",
    "gBase",
    "uBase",
    "guBase",
    "gStep",
    "uStep",
    "guStep",
    "cutA_H",
    "cutA_O",
    "cutB_H",
    "cutB_O",
)
DIFS = {
    "transfer": ("OO", "HH"),
    "replaceA": ("OH", "HH"),
    "replaceB": ("HO", "HH"),
    "afterA": ("OO", "OH"),
    "afterB": ("OO", "HO"),
    "offH_A": ("HH", "ZH"),
    "offH_B": ("HH", "HZ"),
    "offO_A": ("OO", "ZO"),
    "offO_B": ("OO", "OZ"),
    "aloneA": ("OZ", "HZ"),
    "aloneB": ("ZO", "ZH"),
    "addBackA": ("HO", "ZO"),
    "addBackB": ("OH", "OZ"),
    "absShift": ("abs", "HH"),
    "baseShift": ("base", "HH"),
    "absoluteOffset": ("abs", "OO"),
    "underOffset": ("abs", "base"),
    "deltaBase": ("guBase", "HH"),
    "deltaStep": ("guStep", "HH"),
    "diffGU": ("guBase", "guStep"),
    "changeG": ("gBase", "HH"),
    "changeU": ("uBase", "HH"),
    "stepG": ("gStep", "HH"),
    "stepU": ("uStep", "HH"),
    "physA": ("cutA_O", "cutA_H"),
    "physB": ("cutB_O", "cutB_H"),
}
EFFECTS = (*CELLS, *DIFS)
ARMS = tuple(k + c for k in CELLS for c in "DB")
TAILS = 6 * 8 * 4 * 2 * len(EFFECTS) * len(FIELDS)
SEAL = old.SEAL
PLAN = {
    "study": 585,
    "prior": lab_plan.digest(old.PLAN),
    "seed": SEED,
    "channels": GROUPS,
    "codes": CODES,
    "labels": LABELS,
    "arms": ARMS,
    "effects": EFFECTS,
    "contrasts": DIFS,
    "fields": FIELDS,
    "tests": TAILS,
    "family": FAMILY,
    "library": SEAL,
    "585": "192 fresh stems with no case-folded interior overlap through 584. Same two panels, wordings, cues, BN/BD and DN/DB. All 3072 prompts. Restore 38 H5 U and original logits before testing 39. Use frozen bank at live inputs. Host H and opposite O share string and wording, Z is zero response. For each letter compute each product change versus its own unedited product. Rebase changes on the host and round to BF16. Two-letter cells specify 223 then 140. Preserve all other products and host decoder. Check OO versus HH and both single changes and removals. Absolute opposite shifted products (abs) and opposite base plus host changes (base) separate offsets.",
    "586": "At both D-requesting placements require negative HH, positive OO and positive transfer on B logit for a switch. A or B replacement is sufficient only if the single replacement and difference are positive. To show it is required for this crossing require the complementary single replacement negative and the difference from it to OO positive. Nulls are inconclusive. Compare each isolated channel, zero response, add-back and physical deletion of its output column, recovering original shared outputs, hidden state and full vocabulary exactly. Physical cutX_H and cutX_O compare both codes under the same deletion. Track B and neutral requests and strict outcomes separately.",
    "587": "Cross post-SiLU gate and up pre-signal levels versus signal increments independently between cues. In gBase,uBase,guBase replace the indicated levels, in gStep,uStep,guStep replace indicated increments. After BF16 factor and product rounding subtract the new unshifted product and rebase on the native product. Require opposite sign and direct contrast as for transfer. Test guBase minus guStep. Report exact controls, no equivalence from nulls.",
    "588": "Without fitting, extract just 140 gate and up rows in BF16 and their four FP64 D/B shifts from the fixed codes. Forecast product contrast from layer 39 shared input in FP64 without host response or donor. Negative predicts a positive HH B-logit contrast and B answer class. Count exact zeros as misses. Require at least 90 percent in every 96-case slice separately on product signs, HH polarity and B versus non-B before claiming transfer for that endpoint. Compare 223 with inverted class polarity, gate-only and up-only shifts, and constant non-B. This is a descriptive readout, not a token solver. Repeat 581 sign gates, both panels and wordings, both rotation and peer controls (physical norm ratio 0.95-1.05, rotation abs cosine <=0.05), 0.025/131072 per direction, 10000 paired bootstrap draws.",
}


def history():
    five, six, middle = old.history()
    for panel in range(2):
        for bound in range(2):
            for row in old.words(panel, bound):
                for x in row:
                    five.update([frozenset(x[:5]), frozenset(x[1:])])
                    six.add(frozenset(x))
                    middle.add(frozenset(x[1:5]))
    return five, six, middle


@lru_cache(maxsize=1)
def stems():
    five, six, middle = history()
    rng = random.Random(SEED)
    upper = {frozenset(c.upper() for c in v) for v in middle}
    pool = [
        (a, b, c.lower())
        for a, b in itertools.combinations(LETTERS, 2)
        for c in LETTERS
        if c not in (a, b)
    ]
    rng.shuffle(pool)
    result = []
    for i in range(192):
        for j, x in enumerate(pool):
            core = (*x, "AC"[i % 2])
            m = frozenset(core)
            fold = frozenset(c.upper() for c in core)
            if fold in upper or (m | set("BD")) in six:
                continue
            for neutral in rng.sample(LETTERS, len(LETTERS)):
                if neutral in m or neutral.lower() in m:
                    continue
                ends = "BD" + neutral
                a = [m | {c} for c in ends]
                b = [m | set(z) for z in itertools.combinations(ends, 2)]
                if not five.isdisjoint(a) or not six.isdisjoint(b):
                    continue
                result.append(("".join(rng.sample(core, 4)), neutral))
                five.update(a)
                six.update(b)
                middle.add(m)
                upper.add(fold)
                pool.pop(j)
                break
            else:
                continue
            break
        check(len(result) == i + 1, "new middle")
    return result


def words(panel, bound):
    group = GROUPING[bound]
    return [
        [k[0].replace("N", neutral) + mid + k[1].replace("N", neutral) for k in group]
        for mid, neutral in stems()[panel * 96 : (panel + 1) * 96]
    ]


def encode(tok, job):
    result = []
    for panel in range(2):
        for bound in range(2):
            seq = [w for pair in words(panel, bound)[job::3] for w in pair]
            for label in LABELS:
                x = prompts.encode(tok, seq, label)
                check(
                    len(x) == 64
                    and all(
                        [j for j, (a, b) in enumerate(zip(u, v, strict=True)) if a != b]
                        == [55]
                        for u, v in zip(x[::2], x[1::2], strict=True)
                    ),
                    "paired",
                )
                result.append(x)
    return result


@lru_cache(maxsize=1)
def spec():
    ref = old.spec()
    check(
        ref == json.loads((ROOT / "pivot-caper-inputs.json").read_bytes())
        and TAILS <= FAMILY,
        "design",
    )
    return {
        "index": ref["index"],
        "previous": lab_plan.digest(ref),
        "plan": lab_plan.digest(PLAN),
        "block": 0,
        "pairs": lab_plan.digest(stems()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
