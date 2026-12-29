"""Preregister label and slot reads on two new 96-list cohorts before any scores."""

from pathlib import Path

from experiments.cale import full, lab_plan, preflight
from experiments.cale import legend_freeze as z
from experiments.cale import legend_plan as m
from experiments.cale import relaytag_plan as old
from experiments.cale.causal_stats import check

ROOT = Path(__file__).parent
COHORTS = {"195": (280282, 280283), "196": (280286, 280288)}
SEEDS = {
    k: f"lookup-{c}{suffix}"
    for c, pair in COHORTS.items()
    for suffix, k in zip("ab", pair, strict=True)
}
INPUTS = {
    280282: "2b529c524a384de9653f2b1107a71d33cf105eb3cf54a23e63ddcceb138584d1",
    280283: "ec9bcfd13795799770d895c68954949f741a4de604c7d92e8284128b596db6a5",
    280286: "ca22cd46d245eadc6013f212a30a1cbddb61ee4dd4bf555dd8a154f2dbc8f71a",
    280288: "cc0470aab490f2dd3b6b7c385249ee9957507e505d39d8930ca9ab637c014756",
}
MASKS = old.MASKS
BACKGROUNDS = ("plain", "six")
PARTS = ("tag", "digits", "end", "punct", "other", "tail")
TERMS = ("all", "key", "value", *PARTS, *("cut_" + k for k in PARTS))
WIDTH = 13
RULES = {
    "revision": preflight.REVISION,
    "cohorts": {k: list(v) for k, v in COHORTS.items()},
    "input": "Two groups of 96 lists, all 32 variants per list, 4 strata of 24. Skip only duplicate unordered sets of four numbers vs 36-194 or each other. Use tag form, no selection by behavior.",
    "native": z.CONDITIONS["native"],
    "masks": MASKS,
    "basis": z.CONDITIONS["basis"],
    "backgrounds": list(BACKGROUNDS),
    "terms": list(TERMS),
    "design": "At 39 clamp the last input after the original L38 or after replacing only six L38 projections (183). Change the entire preceding K+V, K alone, V alone, or K+V for a region and its complement. Freeze final Q, K, V, gain, residual, indexer and others' MLP inputs. Require exact match to live prefix swap at all K+V. Reinsert removed K,V and restore original. No alteration to weights.",
    "positions": "Relative to end: j=0..3, t=-40+7j. Two candidate entries: tag t (includes [ at j=0), digits t+3,t+4, end t+5, punct t+1,t+2. Other = two unrelated entries t:t+6 and any following opening brackets at t+6 for j<3, except those assigned to punct after candidate slots. Tail = -13:-1. Earlier than -40 must be identical.",
    "prediction": "Label donor: six alone and all with six predict rival. In plain, context alone predicts original. V carries more than K; expect reused label at candidate digits (after tag) over tag alone, end, punctuation, other and tail. Given six, V or digits alone should switch and their removal should retain. Slot donor always retains. Corresponding intervention forecasts no ties, matches against the unchanged receiver truth. Record actual flips and unchanged on entire sample.",
    "early": "Later upstream test at output of 19 and 23 with same parts (tail includes last) predicts label transfer from digits greater than other parts; slot retains. Treat as distinct from the final read.",
    "control": "Same two signed magnitude-group rotations of the achieved change at L39 pre-expert X. Transfer vs plain/six. Cut vs all, also both directions for K vs V. Rotations at X test direction of the write, not generic disruption of K or V.",
    "seeds": z.CONDITIONS["rotations"],
    "decision": "Native gate as in 191-192, >=72 of 96 tracked and >=64 paired in each cell for label, slot, standard, particle. Both outcomes in all 32 cells, both cohorts. Require positive paired lower bounds and four positive panel means on whole label transfer over both absolute rotations and slot. Component requires same for transfer AND removal, its parent whole, and preference requires raw transfer/removal over all siblings. Separate plain and six. Report failures, no location claim if parent fails. Any selective retention claim requires >=90% of originally tracked cases preserved in every slot cell.",
    "bounds": "Stratified paired bootstrap over list, PCG64 291953, 100000 draws, lower .025/512, all 32 cells required jointly. Score=tracked minus rival logit; choice=tracked +1 rival -1 else 0 (including ties). Never count ties as correct.",
}


def sites(row, last=False):
    out = {k: [] for k in PARTS}
    for j, candidate in enumerate(row["candidate"]):
        t = -40 + 7 * j
        if candidate:
            out["tag"].append(t)
            out["digits"].extend((t + 3, t + 4))
            out["end"].append(t + 5)
            out["punct"].extend((t + 1, t + 2))
        else:
            out["other"].extend(range(t, t + 6))
        if j < 3:
            out["punct" if candidate else "other"].append(t + 6)
    out["tail"].extend(range(-WIDTH, 0 if last else -1))
    check(
        len(out["tag"]) == 2
        and sorted(i for indices in out.values() for i in indices)
        == list(range(-40, 0 if last else -1)),
        "partition",
    )
    return out


def names():
    for d in MASKS:
        for b in BACKGROUNDS:
            for k in ("anchor", *TERMS):
                yield f"{d}.{b}.{k}"


def arms():
    return set(names()) | {
        f"{d}.{b}.{k}.null{i}"
        for d in MASKS
        for b in BACKGROUNDS
        for k in (*TERMS, "cut_key", "cut_value")
        for i in range(2)
    }


def forecasts(rows):
    data = z.predictions(rows)
    base = data["target"]
    alt = data["label"]["letter"]
    switch = {
        "anchor",
        "all",
        "value",
        "digits",
        *("cut_" + t for t in PARTS if t != "digits"),
    }
    data["outcomes"] = {
        k: (
            "rival"
            if k.startswith("label.six.") and k.split(".")[-1] in switch
            else "target"
        )
        for k in names()
    }
    data["rival"] = alt
    data["tie"] = False
    data["correct"] = {
        k: [a == b for a, b in zip(vals, data["gold"], strict=True)]
        for k, vals in (("target", base), ("rival", alt))
    }
    return data


def contract(seed):
    rows = m.p.generate(seed)
    return RULES | {
        "seed": seed,
        "rows": lab_plan.digest(rows),
        "tokens": INPUTS[seed],
        "sites": lab_plan.digest([sites(r) for r in rows]),
        "prompts": lab_plan.digest(m.prompts(rows, "tag")),
        "predictions": lab_plan.digest(forecasts(rows)),
    }


def verify(folder):
    rules = preflight.read(folder / "rules.json")
    seed = rules["seed"]
    check(
        folder.name == SEEDS[seed]
        and rules == contract(seed)
        and lab_plan.digest(rules) == SIGNED[seed],
        "changed plan",
    )
    check(
        rules["predictions"]
        == lab_plan.digest(preflight.read(folder / "predictions.json")),
        "forecast",
    )
    return seed


def history():
    from experiments.cale import l38_plan as past
    from experiments.cale.region_audit import include

    seen = past.prior.history()
    for seed in past.FP:
        include(seen, past.generate(seed))
    for seed in (*m.SEEDS, *old.SEEDS, *SEEDS):
        include(seen, m.p.generate(seed))
    check(len(seen) == 7584, "duplicates")
    return len(seen)


SIGNED = {
    280282: "ebfa95f9e916a6d397e33bcebc05cbbfe45df97d21572942a53bcc91732af9b6",
    280283: "0ac7bd88d5e818defc7f93415c55849c5e7eef15e2dc978159bdc3ef30f5c6ca",
    280286: "fa8995bfb72269f5dfc720e17d7f8912e3a2132fec20ff5dbf2507fb0bcafa20",
    280288: "b0bbd98cda0817dc12193fb340b86bf30c0111b6038650547b722f6f745f4e2a",
}
if __name__ == "__main__":
    print("unique", history())
    for seed, name in SEEDS.items():
        folder = ROOT / name
        folder.mkdir(exist_ok=False)
        rules = contract(seed)
        print(seed, lab_plan.digest(rules))
        full.dump(folder / "rules.json", rules)
        full.dump(folder / "predictions.json", forecasts(m.p.generate(seed)))
