"""Locked upstream mediation experiment. Native and projected endpoints are distinct."""

from pathlib import Path

from experiments.cale import full, lab_plan, preflight
from experiments.cale import lookup_plan as prior
from experiments.cale.causal_stats import check

ROOT = Path(__file__).parent
COHORTS = {"197": (280289, 280290), "198": (280292, 280293)}
SEEDS = {
    k: f"courier-{study}{suffix}"
    for study, pair in COHORTS.items()
    for suffix, k in zip("ab", pair, strict=True)
}
INPUTS = {
    280289: "6c6a46db99da48ab33e16a23bf88e44126b6dcca188da6a6d582a97e46af10eb",
    280290: "c5f9864b36a6b661b3bb9e5b6ac5f43358bdc071ba5a36a6a27e81555a6c5098",
    280292: "ee51b1e69c42b299129e4ba422f17fae89ac8e019c6c2c3da53a0d19eef3256a",
    280293: "a74d5be34d2b7e2baf9d5edb63657b54c244a737a57a8456836906ad909ec504",
}
m = prior.m
MASKS = prior.MASKS
PARTS = prior.PARTS
WIDTH = prior.WIDTH
LAYERS = (19, 23)
# (anchor, measured variant, sign) on each branch, in transfer orientation.
CONTRASTS = {
    "send": ("native", "direct", 1),
    "erase": ("direct", "cut", -1),
    "tail": ("native", "tail", 1),
    "prefix": ("native", "prefix", 1),
    "remove": ("prefix", "rest", -1),
    "last": ("native", "last", 1),
    "six": ("native", "six", 1),
    "joint": ("six", "joint", 1),
}
ENDPOINTS = tuple(v[1] for v in CONTRASTS.values())
SOURCES = tuple(f"{i}.{d}.{k}" for i in LAYERS for d in MASKS for k in PARTS)
RULES = {
    "revision": preflight.REVISION,
    "cohorts": {k: list(v) for k, v in COHORTS.items()},
    "input": "All rows. Next 4 nonoverlapping list sets since 196, tag form. Each cohort has 4 strata of 24 and 32 conditions per list. Before scoring, seal inputs, exact locations and both rival predictions.",
    "native": prior.RULES["native"],
    "masks": MASKS,
    "layers": list(LAYERS),
    "regions": list(PARTS),
    "basis": prior.RULES["basis"],
    "seeds": prior.RULES["seeds"],
    "early": prior.RULES["early"],
    "partition": prior.RULES["positions"]
    + " For early swaps tail also includes the final position. Last 40 positions form an exact partition. All earlier tokens identical between paired sources.",
    "swap": "At outputs of 19 or 23 transplant selected token states within the same 8-row batch, then rerun all layers. The complement (full donor except the selected positions) is the same intervention starting at the other member of each pair. Verify composition, undo and reinsert at the early boundary, then replay the restored input against a separately run baseline. No token-dependent PLE after splice.",
    "route": "At input to 39 call original O and early-intervened S, split into earlier P, twelve fixed instruction positions T and last L. Direct SSS. Cut SOS, last OOS. With original last clamped, tail OSO, prefix SSO, rest SOO. Verify K,V restoration with last fixed. Six OOZ and joint OSZ where Z is the actual L38 output with only 183's six directions transferred from S. Receiver query, local gates, final carry and last K,V fixed within each comparison. At L39 retain all nonfinal pre-expert positions of O for endpoint controls, measure direct as actual execution and require identical native and direct readouts.",
    "contrasts": {k: list(v) for k, v in CONTRASTS.items()},
    "predictions": "Existing hypothesis predicts digits best. Separate competitor predicts tag best. For preferred early label region predict opposite for direct, last, six, joint and cut (last stays changed); original when final is native. Reverse the early swap by reindexing to score removal in a full donor. All remaining regions and every slot condition predict original. Both predict unique winner; compute truth separately. No winner model will be selected on these data.",
    "controls": "Every contrast compares with two equal-length permutations on the actual change at pre-expert X39 at the final token. Maintain background exactly and preserve length to relative error <=1e-9 in BF16. This tests specificity of a write at the endpoint only. Compare with slot and other options. A positive direct result requires independent early activation rotations before interpreting the source as specifically coded.",
    "statistics": prior.RULES["bounds"],
    "decision": "Native >=72/96 and >=64/96 paired, same four pair tests and sign checks as 195. Both cohorts and all cells. For each metric, each contrast requires raw effect, label minus slot, label minus each absolute equal-length control, and label minus other (not for other itself). A source requires send and reversed paired cut at early split. For location preference compare against every other part on send. A T route requires source plus erase, tail, prefix, remove, separately by metric. Six requires source and six. For combined require T route plus six and joint. Cross-metric claims require both. Report failures, no strong retention if any relevant slot cell retains <90% of tracked originals.",
    "scope": "Observed behavior (first number for 에서, last for 부터) distinct from truth (always last). No parameter-level claims. Thresholds on continuous score and unique choice reported separately, binary evidence required for individual choice claims.",
}


def keys():
    return ["native"] + [
        f"{s}.{arm}{extra}"
        for s in SOURCES
        for arm in ENDPOINTS
        for extra in ("", ".n0", ".n1")
    ]


def forecasts(rows):
    out = prior.z.predictions(rows)
    out["rival"] = out["label"]["letter"]
    out["tie"] = False
    out["correct"] = {
        k: [a == b for a, b in zip(out[k], out["gold"], strict=True)]
        for k in ("target", "rival")
    }
    out["forecasts"] = {
        model: {
            f"{s}.{arm}": "rival"
            if s.endswith(f".label.{model}")
            and arm in ("direct", "cut", "last", "six", "joint")
            else "target"
            for s in SOURCES
            for arm in ENDPOINTS
        }
        for model in ("digits", "tag")
    }
    return out


def contract(seed):
    rows = m.p.generate(seed)
    return RULES | {
        "seed": seed,
        "rows": lab_plan.digest(rows),
        "tokens": INPUTS[seed],
        "sites": lab_plan.digest([prior.sites(r, True) for r in rows]),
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
        "unsigned plan",
    )
    check(
        lab_plan.digest(preflight.read(folder / "predictions.json"))
        == rules["predictions"],
        "forecasts changed",
    )
    return seed


def history():
    from experiments.cale import l38_plan as past
    from experiments.cale.region_audit import include

    seen = past.prior.history()
    for seed in past.FP:
        include(seen, past.generate(seed))
    for seed in (*m.SEEDS, *prior.old.SEEDS, *prior.SEEDS, *SEEDS):
        include(seen, m.p.generate(seed))
    check(len(seen) == 7776, "duplicate numbers")
    return len(seen)


SIGNED = {
    280289: "587690ce5f321a7dc7b3dabfc9a11ea81dcb18f0376873c10b9b2e4e1de264fe",
    280290: "769a70960c5b78456b14cc36a64790c284fcad4d5d1b9a92c9926a493b592c4d",
    280292: "71a3a37781ff012818c4c88ec428922afd8e14117cf4f7dffd48d7e4b1685eb8",
    280293: "4fb5fb08450692e094411516dda8a461b2d718a23eb939c40d1eefe4466db5f5",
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
