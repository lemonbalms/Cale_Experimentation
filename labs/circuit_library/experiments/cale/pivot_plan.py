"""256. Can the endpoint of a list be changed before the model sees any items?"""

import json
import random
import string
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import lab_plan, preflight, shelf_plan
from experiments.cale.causal_stats import check

ROOT = Path(__file__).resolve().parent
LEVELS = tuple(range(3, 36, 4))
NAMES = ("code", "ko", "en", "ignored")
ABC = string.ascii_uppercase
DONOR = "WXYZ"
PREFIX = 8
STEMS = ("clean", "code.candidate", "code.control", "reload")
EDITS = (
    "cue",
    "bridge",
    "prefix",
    "seen",
    "cross1",
    "cross2",
    "span1",
    "span2",
    "decoy",
    "rebuild",
    "quiet",
)
TASKS = (
    (
        "What does this Python function return? Reply with just the uppercase letter.\ndef pick(a):\n    return a[{}]",
        ("0", "3"),
    ),
    (
        "아래 목록에서 지정한 대문자 하나만 답하세요.\n선택 위치: 맨 {}.",
        ("왼쪽", "오른쪽"),
    ),
    (
        "Reply with just the requested uppercase letter. Choose the item that comes {}.",
        ("first", "last"),
    ),
    (
        "What does this Python function return? Reply with just the uppercase letter.\ndef pick(a):\n    return a[0]  # run[{}]",
        ("0", "3"),
    ),
)
SEED = 280561
RULES = {
    "revision": preflight.REVISION,
    "kit": shelf_plan.KIT,
    "study": 256,
    "levels": LEVELS,
    "stems": STEMS,
    "edits": EDITS,
    "tasks": TASKS,
    "seed": SEED,
    "donor": DONOR,
    "input": "24 pilot lists and 96+96 reserved confirmatory lists. Group by unordered four-letter set. The only change in each pair is one cue 8 tokens before the first element. For each of three tasks (Python index, Korean side, English ordinal), ask for the first and last item. Alternate document numbers in an unused Python comment as the fourth pair. No answer options.",
    "boundary": "Count from the first item token. In the same format exchange the cue [-8], seven later pre-list tokens [-7,0), both, or everything from the first item through the end. Check that a union over all sites starting at -8 reconstructs the partner trajectory including its final scores. Cross1 and cross2 add the fixed contrast over the eight positions from each other format cyclically. Span1 and span2 exclude the cue. Decoy uses the ignored comment. Each donor is computed just once per worker from WXYZ. Donor and recipient lists share no items. Never add a donor activation after the first element appears.",
    "pilot": "Full-vocabulary single-step argmax with a strict win and target-minus-strongest-rival gap. Also report end-to-end changes in the last minus first score. Measure matched code ablation vs control separately. For the six directed language transfers on the seven- and eight-position spans select the layer and scope by the minimum across the two code-Korean directions of the two-way mean increase in preference over absolute decoy change. Use a scope-matched decoy. Resolve ties by shorter span then lower layer. Frozen gates and independent controls required before claiming transfer. No pilot score is confirmation.",
}


def sample():
    rng = random.Random(SEED)
    known = set()
    seqs = []
    while len(seqs) < 216:
        x = "".join(rng.sample(ABC[:-4], 4))
        if frozenset(x) not in known:
            known.add(frozenset(x))
            seqs.append(x)
    return seqs


def prompts(items, tasks=TASKS):
    suffix = '\nInput list:\n["' + '", "'.join(items) + '"]'
    return [t.format(q) + suffix for t, pair in tasks for q in pair]


def encode(tok, items, tasks=TASKS):
    return [
        tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            add_generation_prompt=True,
            reasoning_effort="off",
            return_dict=False,
        )
        for text in prompts(items, tasks)
    ]


def layout(tok, items, letters, tasks=TASKS):
    seq = encode(tok, items, tasks)
    starts = []
    for a, b in zip(seq[::2], seq[1::2], strict=True):
        diff = [k for k, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
        check(len(diff) == 1, "one variable required")
        e = diff[0] + PREFIX
        for u in (a, b):
            check(
                [u[e + 3 * j] for j in range(4)]
                == [letters[ABC.index(c)] for c in items],
                "alignment",
            )
        starts.extend([e, e])
    return seq, starts


def tensors(tok, items, tasks=TASKS):
    labels = [tok.encode(c, add_special_tokens=False) for c in ABC]
    check(
        all(len(t) == 1 for t in labels) and len({t[0] for t in labels}) == 26, "labels"
    )
    letters = [t[0] for t in labels]
    seqs = {}
    for word in [DONOR, *items]:
        seqs[word], starts = layout(tok, word, letters, tasks)
        for i, e in enumerate(starts):
            check(seqs[word][i][:e] == seqs[DONOR][i][:e], "prefix differs")
    return seqs, {
        "rules": lab_plan.digest(RULES),
        "tasks": lab_plan.digest(tasks),
        "items": lab_plan.digest(items),
        "tokens": lab_plan.digest(seqs),
        "letters": letters,
        "start": starts,
        "length": [len(x) for x in seqs[DONOR]],
    }


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        tokenizer = preflight.check_tokenizer(Path(sys.argv[1]))
        for a, b in TASKS:
            pair = encode(tokenizer, DONOR, ((a, b),))
            print(
                "lengths",
                list(map(len, pair)),
                "diff from first",
                [
                    (i - (len(pair[0]) - 18))
                    for i, (x, y) in enumerate(zip(*pair, strict=True))
                    if x != y
                ],
            )
        _, meta = tensors(tokenizer, sample()[:24])
    print(json.dumps(meta, indent=2))
