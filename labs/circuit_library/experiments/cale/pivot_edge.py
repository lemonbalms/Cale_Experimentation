"""265/266. Which pre-list positions are read after layer 19, and by which receivers?"""

import json
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_dial as last
from experiments.cale import pivot_relay as r
from experiments.cale.causal_stats import check

ROOT = r.ROOT
GROUPS = ("265", "266")
SEEDS = (280603, 280607)
LINEAR = r.STAGES["linear"]
FULL = r.STAGES["full"]
# sender slice, recipient slice (relative to first letter), layers
ROUTES = {
    "all": (-8, 0, 0, 18, r.LAYERS),
    "tail": (-8, 0, 11, 18, r.LAYERS),
    "data": (-8, 0, 0, 11, r.LAYERS),
    "linear": (-8, 0, 0, 18, LINEAR),
    "full": (-8, 0, 0, 18, FULL),
    "ltail": (-8, 0, 11, 18, LINEAR),
    "ldata": (-8, 0, 0, 11, LINEAR),
    "ftail": (-8, 0, 11, 18, FULL),
    "cue": (-8, -7, 11, 18, LINEAR),
    "bridge": (-7, 0, 11, 18, LINEAR),
    "early": (-8, 0, 11, 18, LINEAR[:3]),
    "late": (-8, 0, 11, 18, LINEAR[3:]),
}
TAGS = r.old.TAGS + tuple(k + "." + t for t in ROUTES for k in ("add", "block"))
I = {k: i for i, k in enumerate(TAGS)}
CONTRASTS = (
    ("tail", "data"),
    ("linear", "full"),
    ("ltail", "ldata"),
    ("ltail", "ftail"),
    ("cue", "bridge"),
)


def panels():
    known = {
        frozenset(w)
        for group in (r.prior.p.sample(), *r.panels(), *last.panels())
        for w in group
    }
    out = []
    for seed in SEEDS:
        vals = []
        rng = random.Random(seed)
        while len(vals) < 96:
            w = "".join(rng.sample(r.prior.p.ABC[:-4], 4))
            if frozenset(w) not in known:
                vals.append(w)
                known.add(frozenset(w))
        out.append(vals)
    return out


PLAN = {
    "parent": lab_plan.digest(r.PLAN),
    "input": panels(),
    "arms": TAGS,
    "regions": ROUTES,
    "contrast": CONTRASTS,
    "background": "Fresh Korean pairs with the same two prompts. Retain the exchange at exit 15 on all 24 new route arms through exit 19. From there retain the changed post-list state in both families. For add, restore the clean prefix at 19. For block, keep the changed prefix. At 27 restore all pre-list positions to clean. All effects conditional on post-list states already present at 19.",
    "edge": "At each specified attention layer recompute outputs from current branch inputs with just named sender slice taken from prefix (add) or clean (block). Use recomputed outputs only at named receiving positions. Use the branch's own queries, hyperconnection gates, remaining states and subsequent computation. Check all-position add and block exactly equal post27 and post19, respectively, after recomputation. Require duplicates, undo, pre-list match before cue, unaffected reruns, and 40-layer replay.",
    "criteria": "Repeat 260 anchors with full vocabulary and unedited gate. Require prefix and post27 plus paired post27 over post19. Primary joint hypothesis is linear reads of eight pre-list sites into seven tail sites. Require add.ltail to beat post19 and block.ltail, block.ltail to reduce opposite wins and margins relative to post27, add.ltail above absolute limits. Test five ordered contrasts on add and reverse block conditional on receiver success. Early versus late is descriptive. A relative block does not establish full original recovery. No new criterion replaces the failed test of unconditional transfer from 261/262.",
    "thresholds": "124 tests per cohort, two directions separately. Both corrected lower and all four 24-item strata above threshold for strict wins and gap over best rival. Absolute 0.5 and 0, contrasts 0. Same 0.025/256 budget, exact discrete and two 1.2M resamples for continuous. Both panels required.",
}


def prepare(tok):
    seqs = []
    meta = []
    previous = preflight.read(ROOT / "pivot-relay-inputs.json")["meta"]
    for items, tasks, m in zip(panels(), r.prior.SPLITS, previous, strict=True):
        rows, z = r.prior.p.tensors(tok, items, (tasks[1],))
        check(
            all(z[k] == m[k] for k in ("tasks", "rules", "start", "length", "letters")),
            "layout",
        )
        seqs.append(rows)
        meta.append(z)
    return seqs, {"plan": lab_plan.digest(PLAN), "meta": meta}


def inputs():
    record = preflight.read(ROOT / "pivot-edge-inputs.json")
    check(record["plan"] == lab_plan.digest(PLAN), "plan")
    for m, items in zip(record["meta"], panels(), strict=True):
        check(m["items"] == lab_plan.digest(items), "input")
    return record


def metadata(job):
    return {
        "job": job,
        "plan": lab_plan.digest(PLAN),
        "input": lab_plan.digest(inputs()),
        "words": [w for group in panels() for w in group[job::3]],
    }


def terms(x):
    out = r.old.terms(x)

    def contrast(label, top, base):
        for t in range(2):
            for key, field in (("wins", "other"), ("margin", "target_gap")):
                delta = x[top][field][:, t] - x[base][field][:, t]
                out[f"{label}.{top}-{base}.{t}.{key}"] = (delta, 0)

    contrast("later", "post27", "post19")
    contrast("receiver", "add.ltail", "post19")
    contrast("receiver", "post27", "block.ltail")
    contrast("receiver", "add.ltail", "block.ltail")
    for a, b in CONTRASTS:
        contrast(a + "_" + b, "add." + a, "add." + b)
        contrast(a + "_" + b, "block." + b, "block." + a)
    for t in (0, 1):
        out[f"receiver.abs.{t}.wins"] = (x["add.ltail"]["other"][:, t], 0.5)
        out[f"receiver.abs.{t}.margin"] = (x["add.ltail"]["target_gap"][:, t], 0)
    check(len(out) == 124, "family")
    return out


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, info = prepare(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(info, indent=2))
