"""Preregistered 21st-index layer experiment on gated value heads."""

from experiments.cale import causal_layers as layers
from experiments.cale import causal_order as order
from experiments.cale import causal_space as space
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "head-transfer-8"
SEED = 280046
HEADS = 32
WIDTH = 128
BUDGET = 4
PHASES = ("fit", "test")
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "layer": 21,
    "heads": HEADS,
    "width": WIDTH,
    "keep": BUDGET,
    "design": "Exchange after index through before answer values at cut 19, then exchange gated value-head outputs immediately before layer 21 out_proj, for first option value through readout only. 0-based indices. Hold at clean values or send from swapped run. Same joint batch 20-39.",
    "fit": "24 lists, one record ID, two index directions, both languages. Rank individual heads by minimum mean of block and send effects in both languages. Freeze top 4, tie by head id. Disjoint 4-head control minimizes summed squared log ratio of projected clean+swapped RMS and projected difference RMS, one-to-one. Also compare activation change normalized to same projected length per input.",
    "test": "48 new lists, two templates per language, two record IDs and two directions. New option assignments. Controls include ignored record swap, matched and normalized 4 heads, all heads, complement. No refitting.",
    "pass": "Both languages: baseline separation >0, full head exchange effect positive beyond absolute record change (lower 95% bound >0) for both block and send. For chosen heads both block and send must be positive in both directions and panels and have positive lower 95% bounds vs raw and norm-matched controls on paired lists. Use 10000 stratified draws. Require at least half the mean full effect on each panel for a compact explanation, judged separately from detectable effects.",
    "checks": "Headwise float32 reconstruction error vs direct float32 relative norm <1e-5. Model projection vs direct bf16 must match. Whole-set interchange must equal clean or donor at the projection. Exact duplicates through final layer.",
}


def rows(phase, seed=None):
    check(phase in PHASES, "unexpected phase")
    data = order.items(SEED + (phase == "test") if seed is None else seed)
    use = []
    for row in data:
        if row["order"] != "after" or (phase == "fit" and row["panel"] != 0):
            continue
        r = dict(row, id=f"{phase}-{row['id']}")
        if phase == "test":
            v, k, u = r["list"], r["k"], r["u"]
            if r["lang"] == "en":
                query = (
                    f"Which item is number {k} from the right? Count the last one as 1."
                    if not r["panel"]
                    else f"Find entry {k} from the end. Start at 1 on the right."
                )
                r["question"] = f"Record ID {u}.\n{query}\nList: {v}"
            else:
                query = (
                    f"오른쪽 끝에서 {k}번째에 있는 수는 무엇인가요? 맨 끝을 1번째로 셉니다."
                    if not r["panel"]
                    else f"뒤에서 {k}번째 원소를 고르세요. 가장 오른쪽이 첫째입니다."
                )
                r["question"] = f"문서 번호 {u}.\n{query}\n목록: {v}"
            shift = 1 + r["block"] // 4 % 3
            r["options"] = r["options"][shift:] + r["options"][:shift]
            r["gold"] = (r["gold"] - shift) % 4
        use.append(r)
    return use


def scored(phase):
    return [r for r in rows(phase) if phase == "test" or r["u"] == 1]


def contract():
    prior = order.items() + layers.items()
    for seed in (space.SEED, space.WIDE_SEED):
        fit, test = space.datasets(seed)
        prior.extend(fit + test["english"])
    old = {tuple(sorted(r["options"])) for r in prior}
    digests = {}
    for phase, n in zip(PHASES, (24, 48), strict=True):
        data = rows(phase)
        lists = {tuple(sorted(r["options"])) for r in data}
        check(len(lists) == n and not lists & old, "overlap")
        old.update(lists)
        digests[phase] = lab_plan.digest(data)
    return RULES | {"items": digests}


def interventions(selection=None):
    groups = {"all": list(range(HEADS))}
    if selection is None:
        groups.update({str(i): [i] for i in range(HEADS)})
    else:
        chosen, control = selection["chosen"], selection["control"]
        check(
            len(chosen) == len(control) == BUDGET
            and len(set(chosen + control)) == BUDGET * 2
            and set(chosen + control) <= set(range(HEADS)),
            "invalid selected heads",
        )
        groups.update(
            {
                "chosen": chosen,
                "control": control,
                "normalized": control,
                "rest": [i for i in range(HEADS) if i not in chosen],
            }
        )
        groups.update({str(i): [i] for i in chosen})
    return groups


def arms(groups):
    return (
        "base",
        "question",
        *(("ignored",) if "chosen" in groups else ()),
        *(f"{k}-{g}" for g in groups for k in ("hold", "send")),
        "noop",
    )
