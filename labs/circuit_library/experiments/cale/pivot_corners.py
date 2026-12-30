"""Separate both inputs, the bilinear interaction, and rounding on the 389 subjects."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_splithead as prev
from experiments.cale.causal_stats import check

ROOT = prev.ROOT
SEED = 282101
PANELS = prev.PANELS
SOURCES = ("h5", "h5.positive", "h5.negative", "stream")
TASKS = (
    prev.TEMPLATES[0],
    (
        "From the list below, report the {} item exactly. Answer with just one uppercase letter.",
        ("first", "last"),
    ),
)
LABELS = ("copy_first", "copy_last", "report_first", "report_last")
FACTORS = ("gate", "up", "both")
N = 48
PLAN = {
    "prior": prev.spec(),
    "seed": SEED,
    "panels": PANELS,
    "sources": SOURCES,
    "pilot": TASKS,
    "labels": LABELS,
    "subjects": "Repeat 389 exactly, including both ineligible paraphrase cells. Compare all scores, moments, geometry and controls for exact equality before accepting the new diagnostics. No new causal or generalization claim from this replay.",
    "trace": "For shared channel 241 in layer 39 retain only the signed scalar inputs g,u before and after each selected layer 38 intervention. In each background measure the three alternative rounded products and changes at the shared projection and at the outgoing residual. Record motion along the actual column and energy, with the recipient's gate and gains fixed. Use paired full-vocabulary scores from the verified 389 rows.",
    "identity": "With d the natural partner product minus the recipient product and e the manipulated minus recipient product, split sum(d*e)/sum(d*d) into terms u*dg, g*du, dg*du, and product-rounding remainder. Report this fraction with and without multiplication rounding. Repeat from each background, using the original d. Assess both insert and repair shifts relative to their own baseline. Inspect per-item signs, J and counterpart separately. Do not equate projection with mediation.",
    "pilot_rule": "Before confirmation run both templates and both first/last cues on the same 48 new pairs per panel. Each template must pass >=42/48 strict wins, both 24-pair blocks >=19 and both mean leads positive, in both directions on both cues in both panels. No outcome filtering or replacement. Separately reserve 96 additional unseen pairs per panel for confirmation. Pilot reads original scores only. Never include pilot results in confirmation.",
}


@lru_cache(maxsize=1)
def sets():
    f = prev.prev.prev.f
    _, seen = f.d.history()
    for row in f.d.pairs() + f.pairs() + prev.prev.prev.pairs():
        seen.update(map(frozenset, row))
    prior = prev.pairs()
    seen.update(frozenset(x[:-1]) for x, _ in prior)
    full = {frozenset(x) for pair in prior for x in pair}
    check((len(seen), len(full)) == (23200, 384), "prior sets")
    rng = random.Random(SEED)
    panels = []
    for panel in PANELS:
        pool = [
            t
            for t in itertools.combinations(f.p.task.ABC, 5)
            if set(t).isdisjoint(panel)
            and frozenset(t) not in seen
            and all(frozenset((*t, c)) not in full for c in panel)
        ]
        selected = []
        for t in rng.sample(pool, N + 96):
            stem = "".join(rng.sample(t, 5))
            pair = [stem + c for c in rng.sample(panel, 2)]
            seen.add(frozenset(stem))
            full.update(map(frozenset, pair))
            selected.append(pair)
        panels.append(selected)
    check((len(seen), len(full)) == (23488, 960), "disjoint inputs")
    return panels


def pilot(job):
    check(job in (0, 1, 2), "job")
    return [word for panel in sets() for pair in panel[job:N:3] for word in pair]


def reserve():
    return [pair for panel in sets() for pair in panel[N:]]


def encode(tok, words, label):
    encode_one = prev.prev.prev.p.task.encode
    k = LABELS.index(label)
    template = (TASKS[k // 2],)
    a, b = encode_one(tok, "ABCDEF", template)
    check(
        len(a) == len(b) == 64 and [j for j in range(64) if a[j] != b[j]] == [23],
        "anchor",
    )
    rows = []
    for word in words:
        ref = (a, b)[k % 2].copy()
        ref[40:56:3] = [ord(c) - 33 for c in word]
        check(encode_one(tok, word, template)[k % 2] == ref, "positions")
        rows.append(ref)
    return rows


def spec():
    return {
        "plan": lab_plan.digest(PLAN),
        "index": prev.spec()["index"],
        "sets": lab_plan.digest(sets()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
