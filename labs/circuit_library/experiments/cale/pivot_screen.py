"""Reserve stems before running the model. Group permutations by their unordered stem."""

import itertools
import json
import random
import sys
from contextlib import redirect_stdout
from functools import lru_cache
from pathlib import Path
from string import ascii_uppercase as ABC

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_injection as prev
from experiments.cale.causal_stats import check

ROOT = prev.ROOT
ENDS = prev.prev.ENDS
SEED = 281777
FAMILY = 512
PLAN = {
    "seed": SEED,
    "ends": ENDS,
    "template": prev.PLAN["template"],
    "history": prev.frozen()["plan"],
    "family": FAMILY,
    "design": "Paired 192 new stems (96 per cohort). Four quartets ABCD, JKLM, QRST, WXYZ for every stem with randomized cyclic donors fixed before scoring. No previous unordered five-letter item or five-letter stem. Keep all errors.",
    "screen": "Separately draw 3072 new stem sets excluding A-E. For each reserve four random distinct permutations ending in A. Split by stem before screening. Retain every record. Within each split choose one ordering with the least native correct lead per stem. Sort winners of this selection by ascending lead, then Unicode word. Take 96 per split, including all errors up to that cap. Match other endings BCD. Do not count reused selections as independent.",
    "transfer": "Test each selected stem with D, B, C as donors to A. Repeat the natural call, require the same wrong winner within the intervention batches for a stable error. On the three rotations report all-stable and per-rotation corrections, new failures, target minus dose-matched control and cut/undo, plus assigned but unstable cases. Count a correction only if A uniquely wins. Test strict net win over matched control on stable errors using exact paired signs, per independent split, one-sided .025/512. Do not call an effect absent at low power.",
    "mechanism": "For paired stems and error follow-up mix 18+19 at layer 34, compare with 28+29 rescaled at the projection to the same realized norm within 3 percent. Freeze downstream attention or leave it enabled. Measure the effect of removing each shared vector response from 34 to 39 inclusive with restoration. Record loss of correct originals using all four recipients. Confirm or refute the weaker ABCD response with the stem held constant. Separate selected items from the unbiased comparison.",
}


def inventory():
    former = set()
    words = set()
    for group in [*prev.prev.PLAN["panels"], *prev.PLAN["panels"][1:]]:
        for quartet in group:
            former.add(frozenset(quartet[0][:4]))
            words.update(map(frozenset, quartet))
    check((len(former), len(words)) == (416, 1664), "history")
    return former, words


@lru_cache(maxsize=1)
def panels():
    former, used = inventory()
    rng = random.Random(SEED)

    def options(exclude, ends):
        return [
            t
            for t in itertools.combinations(ABC, 4)
            if set(t).isdisjoint(exclude)
            and frozenset(t) not in former
            and all(frozenset((*t, k)) not in used for k in ends)
        ]

    letters = "".join(ENDS)
    possible = options(letters, letters)
    check(len(possible) == 208, "common reservoir")
    paired = [[], []]
    for i, t in enumerate(rng.sample(possible, 192)):
        stem = "".join(rng.sample(t, 4))
        four = [[stem + c for c in rng.sample(group, 4)] for group in ENDS]
        paired[i % 2].append(four)
        former.add(frozenset(t))
        used.update(frozenset(w) for quartet in four for w in quartet)
    screen = [[], []]
    for i, t in enumerate(rng.sample(options("ABCDE", "ABCD"), 3072)):
        perm = rng.sample(list(itertools.permutations(t)), 4)
        screen[i % 2].append(["".join(x) + "A" for x in perm])
    return paired, screen


def batches():
    paired, screen = panels()
    flat = [[w for quad in group for w in quad] for panel in paired for group in panel]
    all_words = [w for group in flat for w in group] + [
        w for panel in screen for group in panel for w in group
    ]
    check(len(all_words) == len(set(all_words)) == 15360, "screen size")
    return [all_words[k : k + 64] for k in range(0, len(all_words), 64)]


def encode(tok, words):
    task = prev.prev.ORDER.prior.task

    def get(w):
        return task.encode(tok, w, (PLAN["template"],))[1]

    base = get("ABCDE")
    check(len(base) == 64 and base[55] == 36 and base[43] == 32, "template")
    seq = {}
    for w in words:
        check(len(w) == len(set(w)) == 5 and all(c in ABC for c in w), "item")
        expected = base.copy()
        expected[43:56:3] = [ord(c) - 33 for c in w]
        check(get(w) == expected, "token alignment")
        seq[w] = expected
    return seq


def inputs(tok):
    seq = encode(tok, [w for batch in batches() for w in batch])
    return seq, {
        "plan": lab_plan.digest(PLAN),
        "words": lab_plan.digest(batches()),
        "tokens": lab_plan.digest(seq),
    }


def frozen():
    m = preflight.read(ROOT / "pivot-screen-inputs.json")
    check(
        m["plan"] == lab_plan.digest(PLAN) and m["words"] == lab_plan.digest(batches()),
        "plan",
    )
    return m


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, meta = inputs(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(meta, indent=2))
