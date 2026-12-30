"""Fresh six-item lists. Freeze the selected head indices and both orientations first."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_prism as prev
from experiments.cale.causal_stats import check

ROOT = prev.ROOT
PANELS = ("JB", "JD")
FRAMES = ("last", "paraphrase", "first")
TEMPLATES = (
    (
        "From the list below, copy the {} item exactly. Reply with just one uppercase letter.",
        ("first", "last"),
    ),
    (
        "From the list below, give the {} entry in order. Respond with one uppercase letter.",
        ("first", "last"),
    ),
)
N = 96
SEED = 281953
CHOICE = {"gate": 5, "up": 5}
SINGLES = tuple(sorted(set(CHOICE.values())))
SITES = ("stream", *(f"h{k}" for k in SINGLES))
SIGNS = ("positive", "negative")
ARMS = (
    "clean",
    "all",
    *(f"rest{k}" for k in SINGLES),
    *(k for site in SITES for k in (site, *(f"{site}.{sign}" for sign in SIGNS))),
    "undo",
)
FACTORS = prev.FACTORS
COLUMNS = ("gate", "up", "both", "gate186", "gate_mirror", "up_mirror", "both_mirror")
FAMILY = 4096
PLAN = {
    "prior": prev.spec(),
    "choice": CHOICE,
    "source_ids": SITES,
    "control_ids": SIGNS,
    "seed": SEED,
    "panels": PANELS,
    "frames": FRAMES,
    "templates": TEMPLATES,
    "factors": FACTORS,
    "columns": COLUMNS,
    "budget": FAMILY,
    "inputs": "Exclude past five-letter sets as prefixes. 96 disjoint five-letter sets per panel. Six different letters in every list. No duplicate full sets. Change only the last item of a pair. Test 64 tokens, cue at 23, terminal item at 55, exact row-rotation replays for all 40 layers. One stem is one observation across all interventions and prompts.",
    "sites": "Exchange the entire final attention write with donor gains at 38 and each selected post-gating head with recipient gains separately. Also evaluate a full attention value swap and a swap of every head except each candidate. Restore the original by a second exchange. Current and donor origins must be identical outside the final token intervention. Recalculate every subsequent function.",
    "controls": "For each site rotate its observed residual change in both directions as in 387. Require relative displacement error and absolute cosine <=3 percent per row. Also require per-factor mirror control on the layer 39 shared output to preserve absolute BF16 displacement exactly and pooled absolute cosine <=0.20 on each corresponding J arm. No dropped observations. Compare insert and repair in separate contexts. Keep 186 as additional gate control.",
    "primary": "On J rows of each last frame test total loss of requested lead and J minus partner, gate movement toward partner (signed numerator), decrease from gate insertion and increase from gate repair. For gate path require all these effects positive, both source controls beaten, both gate interventions stronger than the corresponding mirror and 186. For up path require total loss and up movement toward partner, up insertion INCREASE and up repair DECREASE, both stronger than mirrored movement and both source controls. Test both paths on each site. Test joint product insertion increase, repair decrease separately with the same score criteria. Report complement and strict transitions separately. A donor-direction fraction is not causal mediation.",
    "additional": "For each single head require its movement toward the donor and a decrease of the response when it is left out of the full value swap, separately per factor. If two heads are different, test larger signed movement for each designated factor vs the competing head. Compare J minus partner effect on last vs first, both before and after each source control for total, gate insert/repair, up insert/repair and both insert/repair. For discrete correctness use exact one-sided paired comparisons for total loss, gate insertion loss and repair gains versus own baseline and matched losses or gains within shared eligible pairs.",
    "criteria": "Both J and partner clean must have >=80/96 strict wins, all four blocks >=17/24 wins and positive average lead. For every direction and both alphabets and last frames require all four 24-pair block means and two 1.2M stratified bootstrap lower bounds positive. One sided threshold .025/4096 for all continuous and discrete tests. Require the relevant first eligibility and geometry as well for cue conclusions. No score or correctness claim based on a single cell.",
}


@lru_cache(maxsize=1)
def pairs():
    f = prev.prev.f
    seen, used = f.d.history()
    for pair in f.d.pairs() + f.pairs() + prev.prev.pairs():
        seen.add(frozenset(pair[0][:4]))
        used.update(map(frozenset, pair))
    check((len(seen), len(used)) == (13989, 23008), "history")
    rng = random.Random(SEED)
    reserved = set()
    result = []
    for letters in PANELS:
        pool = [
            t
            for t in itertools.combinations(prev.prev.p.task.ABC, 5)
            if set(t).isdisjoint(letters)
            and frozenset(t) not in used
            and all(frozenset((*t, c)) not in reserved for c in letters)
        ]
        for t in rng.sample(pool, N):
            start = "".join(rng.sample(t, 5))
            row = [start + c for c in rng.sample(letters, 2)]
            used.add(frozenset(t))
            reserved.update(map(frozenset, row))
            result.append(row)
    check(len(reserved) == 4 * N, "whole lists")
    return result


def layout(job):
    check(job in (0, 1, 2), "worker")
    return [
        {
            "panel": label,
            "frame": frame,
            "words": [
                s for pair in pairs()[i * N + job : (i + 1) * N : 3] for s in pair
            ],
        }
        for i, label in enumerate(PANELS)
        for frame in FRAMES
    ]


def encode(tok, layout):
    encode_one = prev.prev.p.task.encode
    anchors = encode_one(tok, "ABCDEF", TEMPLATES)
    check(
        all(len(x) == 64 for x in anchors)
        and anchors[1] != anchors[3]
        and [i for i, (x, y) in enumerate(zip(*anchors[:2], strict=True)) if x != y]
        == [23],
        "templates",
    )
    result = []
    for block in layout:
        index = {"first": 0, "last": 1, "paraphrase": 3}[block["frame"]]
        rows = []
        for word in block["words"]:
            x = anchors[index].copy()
            x[40:56:3] = [ord(c) - 33 for c in word]
            check(
                encode_one(tok, word, (TEMPLATES[index // 2],))[index % 2] == x,
                "letter positions",
            )
            rows.append(x)
        result.append(rows)
    return result


def spec():
    return {
        "plan": lab_plan.digest(PLAN),
        "layout": [lab_plan.digest(layout(j)) for j in range(3)],
        "index": prev.spec()["index"],
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
