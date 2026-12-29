"""Measure the three boundary inputs and their immediate convolution outputs."""

from experiments.cale import causal_slots as slots
from experiments.cale import causal_weight as weight
from experiments.cale import lab_plan, preflight

NAME = "edge-14"
SEED = 280053
PARTS = ("joint", "all", "edge", "far", "letter", "close", "space", "q", "k", "v", "kv")
ARMS = (
    "base",
    "question",
    "ignored",
    "record",
    *(f"{v}-{k}" for v in ("hold", "send") for k in PARTS),
    "noop",
)
LETTERS = "ABCD"
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "arms": list(ARMS),
    "format": "Cyclically rotate the physical order of displayed option labels: 12 lists each starting with A, B, C, D. Keep answer and foil shuffled among the four physical slots. Score A-D in canonical order. Same layout across both languages, index and record pairs. 48 fresh lists. Two panels.",
    "source": "Same 19-cut interchange of positions after ordinal preceding first option digits. Allow changes only through layer 21 selected four gated value heads from first option value. Joint changes whole prefix of input; all changes whole prefix but restores every prefix scan argument. Edge/letter/close/space restrict pre-conv change to last three tokens / label / ) / space. Far excludes last three. Q,K,V,KV use only those receiver scan inputs affected by the edge. Record is a matched send from the record-only source through edge.",
    "tests": "Require edge=all, far=null, exact scan equality after first three receiver positions. Per language, both hold/send positive in both panels and directions and each first-letter stratum, paired lower 95% bound >0 relative to absolute matched record arm. Require positive native preference per language and >25% original accuracy pooled by language. Next require KV minus abs Q paired lower bound >0, positive KV in directions and panels, >=half edge in each panel. Individual letters/positions and interaction descriptive. Bootstrap 10000 draws per paired list stratified on panel. No claim of label invariance without paired relabeling.",
}


def text(r):
    offset = LETTERS.index(r["id"].split("-")[1])
    labels = LETTERS[offset:] + LETTERS[:offset]
    return (
        r["question"]
        + "\n"
        + "  ".join(f"{k}) {r['options'][LETTERS.index(k)]}" for k in labels)
        + "\nAnswer with one letter only."
    )


def rows():
    data = slots.write.fresh(SEED, slots.write.SEED, slots.SEED)
    for r in data:
        offset = r["block"] // 4 % 4
        r["id"] = f"edge-{LETTERS[offset]}-" + r["id"]
        r["gold"] = (r["gold"] + offset) % 4
        v = r["options"]
        r["options"] = v[-offset:] + v[:-offset]
    return data


def contract():
    data = rows()
    return RULES | {
        "rows": lab_plan.digest(data),
        "prompts": lab_plan.digest([text(r) for r in data]),
    }
