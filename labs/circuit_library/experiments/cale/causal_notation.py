"""Test if a single key transports position when notation and counting conventions change."""

from experiments.cale import causal_binding as binding
from experiments.cale import causal_weight as weight
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "notation-18"
SEED = 280057
FORMS = ("digit", "word", "zero", "left")
ARMS = (
    "base",
    *(f"{v}_{f}" for f in FORMS for v in ("same", "flip")),
    "rotate",
    "noop",
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "arms": list(ARMS),
    "forms": list(FORMS),
    "design": "48 new lists, two prompt panels in two languages. Eight natural runs per list/language with two target positions crossed with four notations. Same four numbers and ABCD choices. Balanced physical answer slot per panel and position. Single fixed document ID. No state transfer at 19. Align space by actual first option value boundary, right-pad only after the last scored token.",
    "path": "Change only the input at the space before the first displayed value in layer 21. Pass only its effect on key 15 at the first displayed digit, then the four selected value heads on receiver. For each donor form send the donor for the same or reversed ordinal to every recipient. Check self exact identity for all forms. Angular control uses the opposite ordinal in recipient form, matched within 5% at key 15.",
    "primary": "Per language and form original >25% and positive native preference. Confirm within-digit movement of opposite-minus-current logit and full paired lower >0 vs absolute rotation. Then test digit to/from each of words, zero-based and left-based. Both forms eligible, and in both transfers require flipped donor minus same donor positive in each direction and panel with lower paired 95% bound >0. Classify each pair separately; require both languages. For zero additionally test both directions where the same digit 1 names opposite positions. For each recipient containing 1 the flipped donor also contains 1, require its advantage over the same-ordinal donor to have lower bound >0 and positive means in both panels.",
    "controls": "Report other 4x4 effects descriptively. Paired list bootstrap 10000 draws stratified by template. Explicitly report weak native controls; do not pool failed formats or infer a universal code. Within-notation label conditions do not separate language from wording.",
}


def phrase(lang, panel, k, form):
    word = ("last", "second-to-last")[k - 1]
    ko = ("마지막", "끝에서 두 번째")[k - 1]
    if lang == "en":
        return (
            {
                "digit": f"Which item is number {k} from the right? Count the last one as 1.",
                "word": f"Which item is the {word} in the list?",
                "zero": f"Start with index 0 at the rightmost item and count to the left. Which item has index {k - 1}?",
                "left": f"Which item is number {5 - k} from the left? Count the first one as 1.",
            },
            {
                "digit": f"Find entry {k} from the end. Start at 1 on the right.",
                "word": f"Give the {word} entry.",
                "zero": f"Find index {k - 1} from the end. Start at 0 on the right.",
                "left": f"Find entry {5 - k} from the start. Start at 1 on the left.",
            },
        )[panel][form]
    return (
        {
            "digit": f"오른쪽 끝에서 {k}번째에 있는 수는 무엇인가요? 맨 끝을 1번째로 셉니다.",
            "word": f"목록에서 {ko} 수는 무엇인가요?",
            "zero": f"오른쪽 맨 끝을 0번으로 놓고 왼쪽으로 셉니다. {k - 1}번 수는 무엇인가요?",
            "left": f"왼쪽 끝에서 {5 - k}번째에 있는 수는 무엇인가요? 맨 처음을 1번째로 셉니다.",
        },
        {
            "digit": f"뒤에서 {k}번째 원소를 고르세요. 가장 오른쪽이 첫째입니다.",
            "word": f"{ko} 원소를 고르세요.",
            "zero": f"뒤에서 {k - 1}번 원소를 고르세요. 가장 오른쪽을 0번으로 셉니다.",
            "left": f"앞에서 {5 - k}번째 원소를 고르세요. 가장 왼쪽이 첫째입니다.",
        },
    )[panel][form]


def rows():
    c = binding.cross
    raw = c.link.fresh(SEED, c.link.SEED, c.SEED, binding.SEED)
    data = []
    for i in range(0, len(raw), 4):
        for form in FORMS:
            for r in raw[i : i + 2]:
                row = c.link.layout(r, 0, r["block"] % 4)
                parts = r["question"].splitlines()
                parts[1] = phrase(r["lang"], r["panel"], r["k"], form)
                data.append(
                    dict(
                        row,
                        id=f"form-{form}-{r['id']}",
                        form=form,
                        question="\n".join(parts),
                    )
                )
    check(len(data) == 768, "bad notation sample")
    return data


def contract():
    data = rows()
    return RULES | {
        "rows": lab_plan.digest(data),
        "prompts": lab_plan.digest([lab_plan.text(r) for r in data]),
    }
