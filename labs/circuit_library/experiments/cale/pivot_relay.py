"""261/262. Independent directional tests and paired attention interventions."""

import json
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_joint as old
from experiments.cale import pivot_replica as prior
from experiments.cale.causal_stats import check

ROOT = prior.ROOT
GROUPS = ("261", "262")
SEEDS = (280571, 280577)
LAYERS = tuple(range(20, 28))
REGIONS = {
    "all": tuple(range(18)),
    "data": tuple(range(11)),
    "tail": tuple(range(11, 18)),
    "letters": (0, 3, 6, 9),
    "seps": (1, 2, 4, 5, 7, 8, 10),
    "last": (17,),
    "rest": tuple(range(11, 17)),
}
STAGES = {
    "linear": (20, 21, 22, 24, 25, 26),
    "full": (23, 27),
    "l23": (23,),
    "l27": (27,),
}
TRACKS = tuple(REGIONS) + tuple(STAGES)
TAGS = (
    old.TAGS
    + ("late", "rescue")
    + tuple(d + "." + t for t in TRACKS for d in ("send", "hold"))
)
INDEX = {t: i for i, t in enumerate(TAGS)}
CONTRASTS = (("tail", "data"), ("full", "linear"), ("l27", "l23"), ("last", "rest"))


def panels():
    known = set(map(frozenset, prior.p.sample()))
    out = []
    for seed in SEEDS:
        rng = random.Random(seed)
        group = []
        while len(group) < 96:
            word = "".join(rng.sample(prior.p.ABC[:-4], 4))
            if frozenset(word) in known:
                continue
            known.add(frozenset(word))
            group.append(word)
        out.append(group)
    return out


PLAN = {
    "parent": lab_plan.digest(old.PLAN),
    "samples": panels(),
    "templates": [x[1] for x in prior.SPLITS],
    "arms": TAGS,
    "regions": REGIONS,
    "layers": STAGES,
    "contrasts": CONTRASTS,
    "input": "Two fixed 96-list cohorts, disjoint as sets from each other and all 216 pivot lists. Same two Korean templates, four consecutive groups of 24. Strict full vocabulary first-step winner required. Keep every miss, including ties. Never pool directions or cohorts. No response tokens in input.",
    "batch": "One 64-row shared grouped call at each layer per list. Eight anchor pairs as in 260, two extra pairs and eleven send/hold pairs. Swap the eight positions immediately before first item at exit 15. Restore clean state before first letter after layer 19/23/27 in the three respective anchor arms. Late retains changes only before the list at exit 19. Rescue replaces then restores the entire post-item attention output at every step 20 through 27. Undo, rescue and common histories must replay exactly.",
    "path": "For send, copy only the named attention outputs from prefix to clean. For hold, return only those outputs from clean to prefix. Use absolute positions relative to the first letter. Apply at all of 20 through 27 unless restricted by stage. Late, rescue and all routes reset every pre-letter position to clean at exit 27. Prefix remains unrestricted. No other edits.",
    "tests": "Require the prior Korean native gate per direction and panel. Repeat all four 260 contrasts. Late requires absolute success and gap. Compare 27 and 19 directly. Require prefix and post27 before route claims. All-send must reverse and beat clean and all-hold. All-hold must recover native and beat post27. Require joint original, prefix, post27, send and hold successes on more than half of lists in each direction with corrected limits. Dominance requires a passing route, stronger reversal when sending and stronger restoration when holding vs the complementary subset. Letters vs separators and other comparisons descriptive. No standalone head or weight conclusions.",
    "limits": "Per direction require corrected lower and means in each stratum above threshold. Absolute winner > 0.5 and strongest-rival gap > 0. For paired improvements both > 0. Use exact discrete stratified bootstrap and two seeds of 1.2M margin resamples each with one-sided 0.025/256 across both cohorts. 126 tests per panel. Report a criterion only when passed twice.",
}


def prepare(tok):
    seqs = []
    meta = []
    for group, tasks in zip(panels(), prior.SPLITS, strict=True):
        seq, spec = prior.p.tensors(tok, group, (tasks[1],))
        e = spec["start"][0]
        check(
            spec["letters"] == list(range(32, 58))
            and spec["start"] == [e, e]
            and spec["length"] == [e + 18] * 2,
            "coordinates",
        )
        for w in group:
            for a in seq[w]:
                check(
                    tok.decode(a[e : e + 11])
                    == w[0] + '", "' + '", "'.join(w[1:]) + '"]',
                    "region labels",
                )
        seqs.append(seq)
        meta.append(spec)
    return seqs, {"meta": meta, "plan": lab_plan.digest(PLAN)}


def inputs():
    record = preflight.read(ROOT / "pivot-relay-inputs.json")
    check(
        record["plan"] == lab_plan.digest(PLAN) and len(record["meta"]) == 2,
        "input identity",
    )
    for m, group, tasks in zip(record["meta"], panels(), prior.SPLITS, strict=True):
        check(
            m["tasks"] == lab_plan.digest((tasks[1],))
            and m["items"] == lab_plan.digest(group),
            "cohort",
        )
    return record


def metadata(job):
    return {
        "job": job,
        "plan": lab_plan.digest(PLAN),
        "input": lab_plan.digest(inputs()),
        "words": [w for group in panels() for w in group[job::3]],
    }


def chain(x):
    ok = np.ones((96, 2), bool)
    for name, metric in (
        ("clean", "native"),
        ("prefix", "other"),
        ("post27", "other"),
        ("send.all", "other"),
        ("hold.all", "native"),
    ):
        ok &= x[name][metric].astype(bool)
    return ok.astype(int)


def terms(x):
    out = old.terms(x)

    def compare(label, tag, vs, restore=False):
        for t in range(2):
            for f, field in zip(
                ("wins", "margin"),
                ("native", "gap") if restore else ("other", "target_gap"),
                strict=True,
            ):
                y = x[tag][field][:, t]
                val = y if vs == "abs" else y - x[vs][field][:, t]
                out[f"{label}.{tag}-{vs}.{t}.{f}"] = (
                    val,
                    0.5 if vs == "abs" and f == "wins" else 0,
                )

    compare("late", "late", "abs")
    compare("later", "post27", "post19")
    for vs in ("abs", "clean", "hold.all"):
        compare("route", "send.all", vs)
    for vs in ("abs", "post27"):
        compare("route", "hold.all", vs, True)
    for t, a in enumerate(chain(x).T):
        out[f"route.joint.{t}.wins"] = (a, 0.5)
    for u, v in CONTRASTS:
        compare(u, "send." + u, "send." + v)
        compare(u, "hold." + u, "hold." + v, True)
    check(len(out) == 126, "family")
    return out


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, record = prepare(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(record, indent=2))
