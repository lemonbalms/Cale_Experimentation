"""255. Ten-task screening, before inspecting any new scores. No candidate promotion."""

import hashlib
import json
from pathlib import Path

from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

ROOT = Path(__file__).resolve().parent
TASKS = (
    "math",
    "capital",
    "sort",
    "logic",
    "code",
    "parity",
    "intent",
    "topic",
    "position",
    "sum",
)
MASKS = ("math", "code", "intent")
SITES = (27, 31, 35)
STEMS = (
    "clean",
    *(f"{g}.{k}" for g in (*MASKS, "union") for k in ("candidate", "control")),
    "reload",
)
TAILS = ("readout.erase", "readout.sham1", "readout.sham2", "union.readout")
WORDS = ("A", "B", "C", "D", "Yes", "No")
FORMATS = ("choice", "true", "false")
KIT = "45775daa900c1725c95d95c82ee51b15f0a2fc664445393e754bc81090db4054"
ITEMS = "e605efe8d009329eff42a3519f0bb66dc88459d34617b1677ca35e4f0485650e"
RULES = {
    "revision": preflight.REVISION,
    "manifest": KIT,
    "items": ITEMS,
    "domains": TASKS,
    "words": WORDS,
    "formats": FORMATS,
    "arms": STEMS + TAILS,
    "sites": SITES,
    "scope": "Historical questions, new presentation and interventions. Descriptive screening only. Use all 96 per domain. First and second 48 separately. Capital questions paired by fact, code/position/sum share lists. Do not pool domains or treat alternate formats as independent observations.",
    "protocol": "Three GPUs by index modulo 3. Original grouped expert execution with right padding and length-sorted groups of eight. Keep batch membership fixed across treatments. No model routing decision from labels. Test a four-choice response and a correct and false proposed answer using Yes/No without A-D labels. Positives and negatives are separate prompts. These are verification scores, not free answers or IFEval.",
    "components": "Use only frozen file bundles. Set both gate and up rows and the down column to zero for matched sets and controls within each expert. Restore from the package before testing the next condition. Also test all three together. On clean inputs erase the three readout directions and use each of two controls. Add erasure to the three-way ablation for interference. Demand exact hidden replay after reloading the three-way ablation and toggling the readout twice, on all 40 layers. Exact reproduction does not certify skill isolation.",
    "diagnostic": "A-D sole winner, target logit vs strongest rival, Yes minus No on true vs false proposal with strict paired discrimination (>0), also both truth values correct. For each task and format require clean > candidate AND control > candidate (both readout controls), in accuracy and mean gap in BOTH halves. Require clean >= 60% in each half. Directional exact sign tests on binary outcomes with ties removed, on two-question fact totals for capitals. Correct for 10 tasks x two formats x (three experts x two comparisons + three readout comparisons) = 180 tests, lower error 0.025/180. No new independent-sample claim. Absence of a significant effect is not preservation. Summarize interaction by full-union loss minus summed losses and combined loss minus union and readout losses.",
}


def panel():
    path = ROOT / "shelf-items.json"
    check(hashlib.sha256(path.read_bytes()).hexdigest() == ITEMS, "question archive")
    rows = preflight.read(path)
    check(len(rows) == 960, "size")
    for t, task in enumerate(TASKS):
        group = rows[t * 96 : t * 96 + 96]
        for i, r in enumerate(group):
            check(
                r["group"] == task
                and r["i"] == i
                and len(set(r["options"])) == 4
                and r["gold"] != r["foil"]
                and all(0 <= r[k] < 4 for k in ("gold", "foil")),
                "layout",
            )
        for j in range(0, 96, 12):
            check(
                len({(r["gold"], r["foil"]) for r in group[j : j + 12]}) == 12,
                "balance",
            )
    return rows


def kit(folder):
    obj = preflight.read(
        folder / "manifest.json" if folder != ROOT else folder / "shelf-manifest.json"
    )
    check(
        lab_plan.digest(obj) == KIT
        and obj["revision"] == preflight.REVISION
        and len(obj["files"]) == 243,
        "unknown edition",
    )
    return obj


def prompts(r):
    choices = "  ".join(f"[{l}] {s}" for l, s in zip("ABCD", r["options"], strict=True))
    premise = r["question"] + "\nOptions: " + " | ".join(r["options"])
    return [
        r["question"] + "\n" + choices + "\nAnswer with one letter only.",
        *(
            premise
            + "\nProposed answer: "
            + r["options"][r[k]]
            + "\nIs the proposed answer correct? Reply Yes or No only."
            for k in ("gold", "foil")
        ),
    ]


def tokens(tok, job):
    labels = [tok.encode(w, add_special_tokens=False) for w in WORDS]
    check(
        all(len(x) == 1 for x in labels) and len({x[0] for x in labels}) == 6,
        "answer tokens",
    )
    seq = {}
    for i, r in enumerate(panel()):
        if i % 3 == job:
            for j, text in enumerate(prompts(r)):
                seq[3 * i + j] = tok.apply_chat_template(
                    [{"role": "user", "content": text}],
                    tokenize=True,
                    add_generation_prompt=True,
                    reasoning_effort="off",
                    return_dict=False,
                )
    check(len(seq) == len(set(map(tuple, seq.values()))) == 960, "duplicate prompt")
    groups = sorted(seq, key=lambda i: (len(seq[i]), i))
    batches = [groups[j : j + 8] for j in range(0, len(seq), 8)]
    return (
        seq,
        batches,
        {
            "job": job,
            "tokens": lab_plan.digest(sorted(seq.items())),
            "batches": lab_plan.digest(batches),
            "answers": [x[0] for x in labels],
            "bounds": [min(map(len, seq.values())), max(map(len, seq.values()))],
            "rules": lab_plan.digest(RULES),
        },
    )


if __name__ == "__main__":
    import sys
    from contextlib import redirect_stdout

    kit(ROOT)
    with redirect_stdout(sys.stderr):
        tok = preflight.check_tokenizer(Path(sys.argv[1]))
    print(json.dumps([tokens(tok, j)[2] for j in range(3)], indent=2))
