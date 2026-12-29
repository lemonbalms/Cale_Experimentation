"""263/264. A scalar learned from one unrelated prompt pair, with lexical controls."""

import json
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_relay as previous
from experiments.cale.causal_stats import check

ROOT = previous.ROOT
TASK = previous.prior.p
GROUPS = ("263", "264")
SEEDS = (280589, 280597)
NAMES = ("side", "order")
CUES = (("왼쪽", "오른쪽"), ("처음", "마지막"))
ANCHOR = (
    "입력된 네 글자 중 지정한 위치의 대문자 하나를 답하세요.\n고를 위치: 맨 {}.",
    CUES[0],
)
TEMPLATES = tuple(
    tuple((items[1][0], cue) for cue in CUES) for items in previous.prior.SPLITS
)
TAGS = (
    "clean",
    "swap",
    "mirror",
    "rot+",
    "rot-",
    "erase",
    "half+",
    "half-",
    "restore",
    "post27",
    "post19",
    "bridge",
    "cue",
    "sites",
    "first",
    "last",
)
I = {k: j for j, k in enumerate(TAGS)}


def panels():
    seen = set(
        map(
            frozenset, TASK.sample() + [w for group in previous.panels() for w in group]
        )
    )
    out = []
    for seed in SEEDS:
        rng = random.Random(seed)
        rows = []
        while len(rows) < 96:
            w = "".join(rng.sample(TASK.ABC[:-4], 4))
            if frozenset(w) in seen:
                continue
            seen.add(frozenset(w))
            rows.append(w)
        out.append(rows)
    return out


PLAN = {
    "prior": lab_plan.digest(previous.PLAN),
    "samples": panels(),
    "templates": TEMPLATES,
    "anchor": ANCHOR,
    "donor": TASK.DONOR,
    "arms": TAGS,
    "design": "Two disjoint 96-list groups. Each list has two lexical tasks, left/right and first/last. Same list as unit, aggregate neither tasks nor directions. Limiting input to eight positions immediately before the list at exit 15, fit one flat vector d=right-left and midpoint m from a third fixed Korean prompt pair and WXYZ only. Use a separate duplicate batch of 16 anchor rows. Verify a common basis fingerprint across all workers. No recipient data for fitting, no tie exclusions.",
    "manipulation": "a=dot(x-m,d)/dot(d,d). Mirror x-2*a*d with no cue labels or paired recipient. Erase x-a*d, force x+(q-a)*d for q=-0.5,+0.5. Compare two rotations of each change by +/-90 degrees per adjacent channel pair. Restore by reinserting the saved realized component. Post19/post27 start as mirror then remove all pre-letter changes at exit 19/27. Same-format full swap, cue-only, bridge-only and per-position projections descriptive. No generation or training.",
    "criteria": "Both independent lists of 96 must pass the original gate per lexical task and direction separately. Require the mirror and post27 to beat both rotations and native on opposite wins and gap, plus absolute >0.5 wins and >0 gap. Require s<0 for original first and s>0 for original last in over half. Erasure tested separately vs clean and both half controls on original wins and gap. Each force must write its target in both starting directions above absolute thresholds and over the other force. Joint clean, mirror, post27 and both writes required >0.5 per direction. No general lexical claim unless both tasks pass. Necessity and transport counted separately. Failed original blocks inference for its task.",
    "correction": "128 tests per cohort, each lexical task has 64. Apply four 24-list strata, exact discrete and two fixed 1.2M-draw continuous lower limits with 0.025/256. Require each lower limit and every stratum strictly above threshold.",
}


def prepare(tok):
    seq, base = TASK.tensors(tok, [], (ANCHOR,))
    reference = seq[TASK.DONOR]
    panels_seq = []
    info = []
    for words, tasks in zip(panels(), TEMPLATES, strict=True):
        rows, m = TASK.tensors(tok, words, tasks)
        e = m["start"][0]
        check(
            m["start"] == [e] * 4
            and m["length"] == [e + 18] * 4
            and m["letters"] == list(range(32, 58)),
            "format",
        )
        check(
            all(
                r[e - 7 : e] == reference[0][base["start"][0] - 7 : base["start"][0]]
                for r in rows[TASK.DONOR]
            ),
            "bridge",
        )
        panels_seq.append(rows)
        info.append(m)
    return (
        reference,
        panels_seq,
        {"plan": lab_plan.digest(PLAN), "base": base, "meta": info},
    )


def inputs():
    obj = preflight.read(ROOT / "pivot-dial-inputs.json")
    check(
        obj["plan"] == lab_plan.digest(PLAN)
        and obj["base"]["tasks"] == lab_plan.digest((ANCHOR,)),
        "edition",
    )
    for group, t, m in zip(panels(), TEMPLATES, obj["meta"], strict=True):
        check(
            m["tasks"] == lab_plan.digest(t) and m["items"] == lab_plan.digest(group),
            "cohort",
        )
    return obj


def metadata(job):
    return {
        "job": job,
        "plan": lab_plan.digest(PLAN),
        "inputs": lab_plan.digest(inputs()),
        "words": [w for items in panels() for w in items[job::3]],
    }


def chain(x):
    ok = np.ones((96, 2), bool)
    for tag in ("clean", "mirror", "post27", "first", "last"):
        for t in range(2):
            field = "native" if tag in ("clean", ("first", "last")[t]) else "other"
            ok[:, t] &= x[tag][field][:, t].astype(bool)
    return ok.astype(int)


def terms(x, a):
    out = {}
    joint = chain(x)
    for t, sign in enumerate((-1, 1)):
        for field, gap in (("native", "gap"), ("other", "target_gap")):
            for metric, k, limit in (("wins", field, 0.5), ("margin", gap, 0)):
                if field == "other":
                    for tag in ("mirror", "post27"):
                        v = x[tag][k][:, t]
                        for alt in ("abs", "clean", "rot+", "rot-"):
                            out[f"{tag}.{alt}.{t}.{metric}"] = (
                                (v, limit) if alt == "abs" else (v - x[alt][k][:, t], 0)
                            )
                else:
                    for alt in ("clean", "half+", "half-"):
                        out[f"erase.{alt}.{t}.{metric}"] = (
                            x[alt][k][:, t] - x["erase"][k][:, t],
                            0,
                        )
                u = t if field == "native" else 1 - t
                target, control = ("first", "last") if u == 0 else ("last", "first")
                y = x[target][k][:, t]
                out[f"write.{target}.abs.{t}.{metric}"] = (y, limit)
                out[f"write.{target}.contrast.{t}.{metric}"] = (
                    y - x[control][k][:, t],
                    0,
                )
        out[f"joint.{t}.wins"] = (joint[:, t], 0.5)
        out[f"sign.{t}.wins"] = ((a[:, t] * sign > 0).astype(int), 0.5)
    check(len(out) == 64, "tests")
    return out


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, _, meta = prepare(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(meta, indent=2))
