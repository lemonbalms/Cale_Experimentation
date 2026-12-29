"""250. Historical behavioral pilot of three simultaneous letter swaps."""

import json

import numpy as np

from experiments.cale import lab_plan, preflight, readmap, trio_plan
from experiments.cale.causal_stats import check
from experiments.cale.recombine_data import strength

ROOT = readmap.ROOT
SEED = trio_plan.COHORTS["238"][0]
PANEL = "locus-250a"
MAPS = ("BADC", "CDAB", "DCBA")
KINDS = ("write", "sham1", "sham2", "restore")
TAGS = ("clean", *(f"{word}.{kind}" for word in MAPS for kind in KINDS))
ARITHMETIC = "128e41447633e0b6a542566bb822404940b8c40bfe99bc929f63e203c12964ec"
RULES = {
    "prior": ARITHMETIC,
    "seed": SEED,
    "maps": MAPS,
    "arms": TAGS,
    "sites": readmap.SITES,
    "design": "Historical 238a only, all 48 lists. These three fixed-point-free involutions send each letter to all three alternatives exactly once. Change physical copies of 27,31,35 V matrices only. Include two matched complements and XOR recovery per map. Preserve the original hidden trajectory on recovery and replay all 238a endpoints. Apply the same matrix to every position and every input. No prompts are changed by these edits.",
    "measure": "Unique specified letter wins, retained original wins, mean specified margin over strongest competitor, all-three success within each input, full 6-way endpoint agreement per map. Report both placements and orders plus L/R separately. Also count paired successes on both first prompts, both second prompts, both internal endpoints. No independence claim, no post hoc choice of best swap.",
    "screen": "Carry the native first-slot redirect hypothesis forward only if every map beats both controls in specified choice count and mean margin in both orders, and both native first-slot orders follow all three maps jointly on at least 24/48 lists. Assess collateral changes separately. This threshold is an engineering screen on reused cases.",
}


def arithmetic():
    x = preflight.read(ROOT / "locus-permutation.json")
    check(lab_plan.digest(x) == ARITHMETIC and x["eligible"], "arithmetic")
    return x


def validate(row, prior):
    check(set(row) == set(TAGS), "arms")
    for z in row.values():
        check(
            set(z) == set(readmap.CONDITIONS)
            and np.shape(list(z.values())) == (6, 4)
            and np.isfinite(list(z.values())).all(),
            "scores",
        )
    check(
        row["clean"] == {k: prior[k] for k in readmap.CONDITIONS}, "historical replay"
    )
    for w in MAPS:
        check(row[w + ".restore"] == row["clean"], "recovery")


def evaluate(rows):
    labels = np.array([x["prompt_gold"] for x in trio_plan.generate(SEED)]).reshape(
        48, 4
    )
    labels = np.column_stack([labels, labels[:, :2]])
    hits = {}
    effects = {}
    gate = True
    for word in MAPS:
        new = np.array(list(map("ABCD".index, word)))[labels]
        check(np.all(new != labels), "fixed point")
        table = {}
        hits[word] = {}
        for kind in ("clean", *KINDS):
            tag = kind if kind == "clean" else word + "." + kind
            z = np.asarray([[r[tag][c] for c in readmap.CONDITIONS] for r in rows])
            result = strength(z, new)
            accepted = result["choice"] > 0
            keep = strength(z, labels)["choice"] > 0
            hits[word][kind] = accepted
            table[kind] = {
                "target": accepted.sum(0).tolist(),
                "retained": keep.sum(0).tolist(),
                "margins": result["margin"].mean(0).round(8).tolist(),
                "paired": [int(accepted[:, j : j + 2].all(1).sum()) for j in (0, 2, 4)],
                "all_six": int(accepted.all(1).sum()),
            }
        for sham in ("sham1", "sham2"):
            for metric in ("target", "margins"):
                for j in (0, 1):
                    gate &= table["write"][metric][j] > table[sham][metric][j]
        effects[word] = table
    all_maps = {}
    for kind in KINDS:
        both = np.stack([hits[word][kind] for word in MAPS]).all(axis=0)
        all_maps[kind] = {
            "target": both.sum(0).tolist(),
            "paired": [int(both[:, j : j + 2].all(1).sum()) for j in (0, 2, 4)],
            "all_six": int(both.all(1).sum()),
            "first_rows": (np.flatnonzero(both[:, :2].all(1)) + 1).tolist(),
        }
    return {
        "effects": effects,
        "all_maps": all_maps,
        "screen": bool(gate and all_maps["write"]["paired"][0] >= 24),
    }


def main(root):
    ar = arithmetic()
    hashes = {}
    rows = [None] * 48
    signatures = None
    for j in range(3):
        ref = readmap.source(root, SEED, j)
        path = f"{PANEL}/redirect-{j}.json"
        a = preflight.read(root / path)
        check(
            a["rules"] == lab_plan.digest(RULES)
            and a["seed"] == SEED
            and a["job"] == j
            and a["source"] == lab_plan.digest(ref)
            and a["blocks"] == ref["blocks"],
            "source",
        )
        hashes[path] = lab_plan.digest(a)
        if signatures is None:
            signatures = a["matrices"]
        check(
            signatures == a["matrices"]
            and set(signatures) == set(map(str, readmap.SITES)),
            "matrices",
        )
        for i, d in signatures.items():
            check(set(d) == set(TAGS) - {"clean"}, "missing matrix")
            for w in MAPS:
                check(
                    d[w + ".write"] == ar["sites"][i]["rows"][w]["edited"]
                    and d[w + ".restore"] == ar["sites"][i]["rows"]["ABCD"]["edited"],
                    "matrix mismatch",
                )
                check(len({d[w + "." + kind] for kind in KINDS}) == 4, "identical sham")
        for row, base in zip(a["rows"], ref["results"], strict=True):
            validate(row, base["scores"])
        rows[j::3] = a["rows"]
    return {
        "rules": lab_plan.digest(RULES),
        "hashes": hashes,
        "matrices": signatures,
    } | evaluate(rows)


if __name__ == "__main__":
    print(json.dumps(main(ROOT), indent=2, allow_nan=False))
