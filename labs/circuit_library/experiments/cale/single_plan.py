"""New 214/215 lists. One changed boundary for the path test, a separate matched failure test."""

from pathlib import Path

from experiments.cale import full, lab_plan, preflight
from experiments.cale import spacing_plan as first
from experiments.cale.causal_stats import check

ROOT = Path(__file__).parent
COHORTS = {"214": (280375, 280378), "215": (280380, 280383)}
SEEDS = {
    s: f"single-{g}{a}"
    for g, pair in COHORTS.items()
    for s, a in zip(pair, "ab", strict=True)
}
INPUTS = {
    280375: "ba808e0abaa3aa930a2a78804e0b625bf82055e3f39eb4cc8588aeefd63854fb",
    280378: "2a4e9fca6608440812633a41a175006d3a3fd296b125d2f3c19998c340909555",
    280380: "4f640c13c9e7fda3f44c98dfc812e675bf978c9eb701dad7eca5fc7b8015dec0",
    280383: "8f494fe80ec112f3676549133c599bb2defc0ed000e3c8f329eb9363f9678cf9",
}
SIGNED = {
    280375: "9c3f83b3ba21584cc3737a0f0f2d6dc0a78a5684d401338bc709f412789ae724",
    280378: "08ac8807d0f04a91f8bb8b12695bfcef22770fa273af8526edad7f7d39f0ffcf",
    280380: "b2efcbd446ce2dc52f86d8703cb08f7b6efd7e9ce66bcbd51011574e8070550b",
    280383: "99cf8e39d33c48ae1e5c654b14793283fe750526dcaf87f21982c5fdc23f9ec1",
}
FORMS = (-1, 0, 1, 2, 4)
PAIRS = ("BD", "AD", "CD", "BC")
ROWS = 72
MAIN = 40
ARMS, KEYS = first.ARMS, first.KEYS
RULES = {
    **first.RULES,
    "cohorts": {g: list(pair) for g, pair in COHORTS.items()},
    "prior": "New tests after BOTH 212 and 213 failed in cell 38, especially D in BD. No intervention or promotion of those cohorts. First four eligible seeds after 280367, exclude all 9168 prior lists. Keep failed six-form study separate.",
    "forms": {str(f): first.RULES["forms"][str(f)] for f in FORMS},
    "native": first.RULES["native"].replace(
        "48 cells",
        "40 cells for the path task, 94 original and 95 with zero or one fusion",
    ),
    "primary": first.RULES["primary"].replace("0,1,2,3,4", "0,1,2,4"),
    "diagnostic": "Separate 32 native rows on each of these very same lists. Do not pool them with the path cells or treat duplicated prompts as new trials. Same second target number, 4 label pairs BD AD CD BC in both directions with the two remaining labels in balanced order. Same visible text within a mask quartet. Require baseline mask 0, ascending BD, at least 72 correct and both metrics positive by panel and lower bound for error attribution. Independent of path eligibility. No activation edits on these rows.",
    "failure": "Query slot 2 with BD in ascending order (answer D). Predict a larger fall in intact correct margin and signed unique win for double fusion (3) versus standard (0) than for any of AD, CD, BC in the same lists. Also require 0,1,2 each better than 3 in BD. Separately require more unique B after 3 than 0, and B more frequent than A or C under 3 for BD. Additional test of nonadditivity requires 1+2-0-3 positive in both metrics, independent of those effects. Opposite orders descriptive. No claim that B denotes position rather than a literal distractor.",
    "stats": first.RULES["stats"]
    + " Native-only diagnostic uses the same cutoff in each cohort, not repeated across expert settings. No confirmation from 212/213 or the pilot.",
}


def unique():
    q = first.old.prior.previous
    return len(
        q.f.history(
            (
                *q.prior.SEEDS,
                *q.SEEDS,
                *first.old.prior.SEEDS,
                *first.old.SEEDS,
                *first.SEEDS,
                *SEEDS,
            )
        )
    )


def generate(seed):
    check(seed in SEEDS, "unregistered seed")
    source = first.crossed(seed)
    rows = []
    for block in range(48):
        group = source[48 * block : 48 * block + 48]
        main = [
            r | {"id": r["id"].replace("spacing-", "single-", 1), "role": "path"}
            for r in group
            if r["mask"] != 3
        ]
        # All inputs in the diagnostic change only tokens/letters, fixing the second number as target.
        sample = group[2]
        diag = []
        for mask in range(4):
            for j, pair in enumerate(PAIRS):
                tail = "".join(c for c in "ABCD" if c not in pair)
                if (block // 3) % 2:
                    tail = tail[::-1]
                for flip in (0, 1):
                    labels = (pair[::-1] if flip else pair) + tail
                    diag.append(
                        sample
                        | {
                            "id": f"failure-{seed}-{block}-{mask}-{j}-{flip}",
                            "letters": labels,
                            "side": j,
                            "order": pair + tail,
                            "swap": flip,
                            "mask": mask,
                            "prompt_gold": "ABCD".index(labels[1]),
                            "role": "failure",
                        }
                    )
        check(
            len(main) == MAIN
            and len(diag) == 32
            and all(
                r["slot"] == 1
                and r["options"][1] == r["list"][-1 if r["cue"] else 0]
                and r["letters"][1] == "ABCD"[r["prompt_gold"]]
                for r in diag
            ),
            "diagnostic pairing",
        )
        rows.extend(main + diag)
    check(len(rows) == len({r["id"] for r in rows}) == 48 * ROWS, "incomplete cohort")
    return rows


def batch_inputs(seed, tok):
    rows = generate(seed)
    ids, info = first.inp.encode(rows, tok)
    for i, t in enumerate(ids):
        start = i // ROWS * ROWS + i % 8
        if rows[i]["role"] == "path":
            ref = ids[start + 8]
            raw = ids[start]
            check(
                raw[-40:] == ids[start + 16][-40:]
                and tok.decode(ref).replace("\n [", "\n[", 1) == tok.decode(raw),
                "space",
            )
            if i == start:
                continue
        else:
            ref = ids[start + MAIN]
        check(
            tok.decode(t) == tok.decode(ref) and len(t) == len(ref) == 95,
            "changed visible task",
        )
    return rows, ids, info


def predictions(rows):
    y = [r["prompt_gold"] for r in rows]
    return {
        "base": y,
        "swap": [y[i ^ 1] for i in range(len(y))],
        "path": [i for i, r in enumerate(rows) if r["role"] == "path"],
    }


def contract(seed):
    rows = generate(seed)
    return {
        "seed": seed,
        "rules": RULES,
        "inputs": INPUTS[seed],
        "rows": lab_plan.digest(rows),
        "predictions": lab_plan.digest(predictions(rows)),
    }


def verify(folder):
    obj = preflight.read(folder / "rules.json")
    seed = obj["seed"]
    check(
        folder.name == SEEDS[seed]
        and obj == contract(seed)
        and lab_plan.digest(obj) == SIGNED[seed]
        and lab_plan.digest(preflight.read(folder / "predictions.json"))
        == obj["predictions"],
        "contract drift",
    )
    return seed


if __name__ == "__main__":
    check(unique() == 9360, "overlap")
    for seed, name in SEEDS.items():
        obj = contract(seed)
        check(lab_plan.digest(obj) == SIGNED[seed], "unsigned plan")
        folder = ROOT / name
        folder.mkdir(exist_ok=False)
        full.dump(folder / "rules.json", obj)
        full.dump(folder / "predictions.json", predictions(generate(seed)))
