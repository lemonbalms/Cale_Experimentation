"""257/258. Two fixed 96-list panels. Do not inspect edited runs before the native gate."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_plan as p
from experiments.cale.causal_stats import check

ALT = tuple(
    (a, tuple(b))
    for a, b in [
        [
            "Which one capital letter is returned for the input? Give only the Python result.\ndef select(items):\n    return items[{}]",
            ["0", "3"],
        ],
        [
            "입력 목록에서 한 글자만 골라 그대로 쓰세요.\n가져올 원소: 맨 {}.",
            ["왼쪽", "오른쪽"],
        ],
        [
            "Answer using only one uppercase letter from the input. Select whichever is {}.",
            ["first", "last"],
        ],
        [
            "Which one capital letter is returned for the input? Give only the Python result.\ndef select(items):\n    return items[0]  # tag[{}]",
            ["0", "3"],
        ],
    ]
)
ROOT = p.ROOT
GROUPS = ("257", "258")
SPLITS = (p.TASKS, ALT)
START = 24
N = 96
GATE = {
    "pilot_rules": lab_plan.digest(p.RULES),
    "tasks": SPLITS,
    "samples": p.sample(),
    "format": "Forced first step over entire vocabulary with reasoning off, no choices. Equal scores are failures. 24 pilot sets excluded. Four consecutive strata of 24 new lists per cohort. Primary unit the unordered list, two directions paired. Cohort 258 changes wording and variable. Do not pool repeated questions or exclude misses.",
    "required": "For each active task and each endpoint separately require at least 80/96 sole correct full-vocabulary winners and 17/24 in every stratum, and a positive mean strongest rival gap per stratum in each cohort. Require 80/96 sole first winners for either version of the ignored cue. Failures block inference about that task and all claims requiring it. Never refit on a failed cohort.",
    "native": "Hash unedited outputs on all prompts before applying any causal manipulation. Check the same raw outputs bit-for-bit at replay. Two cue values per task within each list. If any native arm fails, report all tasks and do not substitute another test.",
}


def panels():
    words = p.sample()
    check(
        len(words) == len(set(map(frozenset, words))) == START + N * 2
        and all(
            len(w) == len(set(w)) == 4 and set(w).isdisjoint(p.DONOR) for w in words
        ),
        "word identities",
    )
    return (words[START : START + N], words[START + N :])


def inputs(tok):
    result = []
    for words, tasks in zip(panels(), SPLITS, strict=True):
        seq, meta = p.tensors(tok, words, tasks)
        check(
            meta["letters"] == list(range(32, 58))
            and all(
                n - e == 18 for e, n in zip(meta["start"], meta["length"], strict=True)
            ),
            "token alignment",
        )
        result.append((seq, meta))
    return result


def verify(meta):
    obj = preflight.read(ROOT / "pivot-inputs.json")
    check(
        obj["plan"] == lab_plan.digest(GATE) and obj["meta"] == meta and len(meta) == 2,
        "gate identity",
    )
    for spec, items, tasks in zip(meta, panels(), SPLITS, strict=True):
        check(
            spec["rules"] == lab_plan.digest(p.RULES)
            and spec["tasks"] == lab_plan.digest(tasks)
            and spec["items"] == lab_plan.digest(items),
            "panel",
        )


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        tok = preflight.check_tokenizer(Path(sys.argv[1]))
        meta = [r[1] for r in inputs(tok)]
    print(json.dumps({"plan": lab_plan.digest(GATE), "meta": meta}, indent=2))
