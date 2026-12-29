"""318–319. Separate list order, alphabetic order and a variable name."""

import itertools
import json
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_fork as prior
from experiments.cale.causal_stats import check

ROOT = prior.ROOT
GROUPS = ("318", "319")
SEEDS = (281503, 281509)
PAST = [*prior.PAST, *prior.panels("fork"), *prior.panels("crossread")]
ORIGINAL, PY = prior.FORMATS["crossread"]
CONDITIONS = {
    "ambiguous": ORIGINAL,
    "written": ("Use the written list order. " + ORIGINAL[0], ORIGINAL[1]),
    "alphabetic": ("Use alphabetical order. " + ORIGINAL[0], ORIGINAL[1]),
    "copy": (
        "From the list below, copy the {} item in the given order. Reply with just one uppercase letter.",
        ORIGINAL[1],
    ),
    **{
        k: (PY[0].replace("(a)", "(" + k + ")").replace("a[", k + "["), PY[1])
        for k in ("a", "x", "z", "items")
    },
    "koA": prior.FORMATS["fork"][0],
    "koB": prior.FORMATS["fork"][1],
}
SHAPES = ((1, 0, 3, 2), (3, 1, 0, 2), (1, 3, 2, 0), (3, 2, 1, 0))
FAMILY = 256


def available(past):
    seen = {frozenset(w) for panel in past for w in panel}
    return [
        "".join(w)
        for w in itertools.combinations(prior.task.ABC[1:22], 4)
        if frozenset(w) not in seen
    ]


def panels():
    pool = available(PAST)
    both = []
    for seed in SEEDS:
        rng = random.Random(seed)
        rng.shuffle(pool)
        words = []
        for shape in SHAPES:
            for _ in range(24):
                w = pool.pop()
                ix = list(shape)
                # Shuffle non-fixed interior ranks while keeping the relations.
                if rng.randrange(2):
                    ix[1], ix[2] = ix[2], ix[1]
                if shape[:1] != (3,) and shape[-1] == 2 and rng.randrange(2):
                    ix[0], ix[-1] = ix[-1], ix[0]
                words.append("".join(w[j] for j in ix))
        both.append(words)
    return both


PLAN = {
    "parent": lab_plan.digest(prior.plan("crossread")),
    "groups": GROUPS,
    "seeds": SEEDS,
    "samples": panels(),
    "templates": CONDITIONS,
    "design": "Every first and last differs from its alphabetic answer. Four strata: neither endpoint is the reverse extreme, first is max only, last is min only, both reversed. Use previously unseen sets from B to V. All ten pairs on the same 96 lists per cohort. Strict first output over the whole vocabulary. 64 distinct unpadded rows of a single format per batch.",
    "questions": "Is the ambiguous first reproduced as alphabetic rather than positional? Can an explicit order cue causally shift both choices? Do the absent uppercase letters A, X, Z track lower-case Python variable renaming?",
    "tests": "On both instructions test ambiguous alphabetic minus position and its reverse, written vs ambiguous position gain, alphabetic vs ambiguous alphabetical gain, written vs alphabetic gains for both designated rules and their within-format preferences. For each ordered variable pair test uppercase preference under its own name versus the other, and absence of that name with items. Both scores (wins and strongest competitor margin), positive in each stratum, one-sided .025/256 adjusted lower bound with exact integer tails and two independent 1.2M margin draws. No post-hoc reassignment.",
    "criteria": "Require both cohorts and both scores. Rule separation requires both within preferences and both direct contrasts. A name-tracking pair requires both signed changes, not merely loss of A. Native eligibility per format requires both sides >=80/96, >=17/24 each and positive stratum margin. Alphabetic scoring applies only to alphabetic. No postselection of lists.",
    "followup": "Priority for intervention: Korean A and B for disjoint donor transport if both eligible, then first passing position format from written, copy and first passing code format from items, x, z, a. An empty category is a failed gate. Recheck native baselines in every intervention sample.",
}


def prepare(tok, words, fmt):
    ids = {c: tok.encode(c, add_special_tokens=False) for c in prior.task.ABC}
    check(list(ids.values()) == [[i] for i in range(32, 58)], "letter vocabulary")
    seq = {w: prior.task.encode(tok, w, (fmt,)) for w in words}
    n = len(seq[words[0]][0])
    e = n - 18
    base = seq[words[0]]
    diff = [i for i, (a, b) in enumerate(zip(*base, strict=True)) if a != b]
    check(len(diff) == 1 and diff[0] < e, "one instruction token")
    for w, rows in seq.items():
        for row, orig in zip(rows, base, strict=True):
            ref = orig.copy()
            for i, c in enumerate(w):
                ref[e + 3 * i] = ids[c][0]
            check(
                row == ref and len(row) == n and tuple(row[-7:]) == prior.sites.SUFFIX,
                "aligned list",
            )
    return seq, {
        "start": e,
        "length": n,
        "cue": diff[0] - e,
        "digest": lab_plan.digest(seq),
    }


def inputs(tok):
    words = list(itertools.chain.from_iterable(panels()))
    all_rows = {}
    meta = {}
    for label, template in CONDITIONS.items():
        all_rows[label], meta[label] = prepare(tok, words, template)
    for k in ("x", "z"):
        for w in words:
            for a, b in zip(all_rows["a"][w], all_rows[k][w], strict=True):
                check(
                    sum(i != j for i, j in zip(a, b, strict=True)) == 2,
                    "only two variable tokens",
                )
    return all_rows, {"plan": lab_plan.digest(PLAN), "meta": meta}


def frozen():
    v = preflight.read(ROOT / "pivot-order-inputs.json")
    check(v["plan"] == lab_plan.digest(PLAN), "order plan")
    return v


def metadata(job):
    check(job in range(3), "job")
    return {
        "job": job,
        "input": lab_plan.digest(frozen()),
        "plan": lab_plan.digest(PLAN),
        "words": [w[job::3] for w in panels()],
        "formats": list(CONDITIONS),
    }


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, m = inputs(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(m, indent=2))
