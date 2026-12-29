"""Independent confirmation set stays unopened. Reuse the 48 pilot lists only."""

import json
import sys
from pathlib import Path

from experiments.cale import flank_inputs as f
from experiments.cale import full, lab_plan, preflight
from experiments.cale.causal_stats import check

FORMS = ("notice", "edge", "given")
NOTICE = "보기 순서가 섞여 있습니다. 고른 수 바로 앞의 대괄호에 적힌 글자로 답하세요."
TOKENS = {
    280303: (
        "4701a7577e1723688766a969e2bd64d53ce53da8a3403eed36c87e7b42bd60a0",
        "0c0ed7832990c70e88ff536e06a5cc5ddf996de2638760599bfc6d3bc1278be6",
        "441a3c743a3785e827bae888694cfb1e4090448bddcd3c0bd6ccd871a086a25c",
    ),
    280306: (
        "b9f9b438691cb39346259343a9aaae8155c99efb63a37c51ea4d506ed7a7cf8c",
        "ec69b3ad5d2d0bc8a85897136ae4f7e88d90bc9b116e58081d51cc1bf6851713",
        "219765350760423fd2acce7ecedb91e66bc242ce77d48c58880b9e25b92af2f2",
    ),
    280307: (
        "23471dd26ecc50831afb373ec6f0a29018c8dd998ab68c3594c24c419658f7f3",
        "d69db19277710d410e096936dc599e319ce49b4024bd313243c6a84c8d5baac1",
        "882251bfd8fb74256dc49dc709daccc7460262b5b20b1ce1a185a74e43fa07d4",
    ),
    280308: (
        "6b96373e4981b4de48195e0da81fd218911642f0621820c448259caef2c581a1",
        "e64b2597ded068101f5f59e1ad162a2a2dd97df9bc601a92c5bcb65ce57387cd",
        "75dee9bcbbfa6ab7cfe0bb03734c8d00e977edbc5f2744f4372a9998d62ac056",
    ),
    280312: (
        "0d20157a134006383e87d06faf809abcc2d6a6b3356f62f113c19db4d1d4676e",
        "fee7edcedcbf6b8123300e1fa80ff248e548956b22407397ca80020152a90436",
        "126622956cca6019f0f1ffa935677602e7680165c21ba5f6f216ab98a39b0e59",
    ),
}
SIGNED = {
    "notice": "8d99c57c4ca5cc0b65665f02f8319c3192d80ee8ebf190d886139b022158717a",
    "edge": "9fc6c4b72e32d9387ebed4b8497e28a513d30a4a0f4075b9c6dcd7c5e0b06444",
    "given": "a89307cb4ae1f858c8f03e27f91b99e282a31011e0f4915a4899259478c478dc",
}
RULES = {
    "previous": "flank-201 both failed. No rescue of previous claim. Use the same 48 discovery lists for development, retain blocked 96+96.",
    "forms": list(FORMS),
    "choice": "Select FIRST passing in listed order, same minimum 36 / 32 and positive 24-list panel test. If none passes, keep failures. No confirmatory scores for prompt choice.",
    "design": "Always keep the choose ending as source template. notice prepends a printed-letter reminder. edge replaces the question with explicit first/last. given asks directly for one of those two numbers. edge/given change the operation, no particle inference. Both use actual gold and separately record last-number letter. Keep all 32 original position x mask conditions and 6 pairing requirements including the question contrast.",
    "confirmation": f.RULES["native"],
    "stats": f.RULES["statistics"],
    "revision": preflight.REVISION,
    "confirm": f.RULES["confirm"],
}


def generate(seed, form):
    check(form in FORMS, "unknown form")
    rows = f.generate(seed, "choose")
    for r in rows:
        i = r["suffix"]
        header, question, numbers = r["question"].splitlines()
        if form == "notice":
            header = header + "\n" + NOTICE
        elif form == "edge":
            question = (
                "목록의 맨 " + ("뒤" if i else "앞") + "에 있는 수를 골라 주세요."
            )
        else:
            chosen = r["list"][-1 if i else 0]
            question = f"숫자 {chosen}에 해당하는 보기를 골라 주세요."
        r["question"] = f"{header}\n{question}\n{numbers}"
        r["id"] = r["id"].replace("-choose-", "-" + form + "-")
        r["prompt_gold"] = r["gold" if i or form == "notice" else "mirror"]
    f.verify_rows(rows)
    return rows


def targets(rows):
    return f.targets(rows) | {
        "gold": [r["prompt_gold"] for r in rows],
        "last": [r["gold"] for r in rows],
    }


def encode(seed, form, tok):
    rows = generate(seed, form)
    return rows, *f.encoded(rows, tok, "particle" if form == "notice" else form)


def signature(form):
    rows = generate(f.DISCOVERY, form)
    return {
        "rules": RULES,
        "seed": f.DISCOVERY,
        "form": form,
        "rows": lab_plan.digest(rows),
        "targets": lab_plan.digest(targets(rows)),
        "sites": lab_plan.digest([f.prior.sites(r) for r in rows]),
        "tokens": TOKENS[f.DISCOVERY][FORMS.index(form)],
    }


class Repeat:
    WIDTH = 13

    def __init__(self, form):
        self.form = form
        self.name = "flank-repeat-" + form
        self.INPUTS = {f.DISCOVERY: TOKENS[f.DISCOVERY][FORMS.index(form)]}
        self.SIGNED = {f.DISCOVERY: SIGNED.get(form)}

    def batch_inputs(self, seed, tok):
        return encode(seed, self.form, tok)

    def verify(self, folder):
        obj = preflight.read(folder / "rules.json")
        check(
            folder.name == self.name
            and obj == signature(self.form)
            and lab_plan.digest(obj) == self.SIGNED[f.DISCOVERY],
            "changed repeat",
        )
        return f.DISCOVERY


def choose():
    from experiments.cale import flank_baseline as b

    old = b.choose()
    check(
        old == preflight.read(f.ROOT / "flank-selection.json")
        and old["selected"] is None,
        "first screen",
    )
    results = {}
    for form in FORMS:
        spec = Repeat(form)
        rows = generate(f.DISCOVERY, form)
        raw, refs = b.reference(f.ROOT / spec.name, spec, rows)
        results[form] = b.grade(raw.reshape(48, 2, 16, 4), b.labels(rows)) | {
            "references": refs
        }
    return {
        "previous": lab_plan.digest(old),
        "grades": results,
        "selected": next((k for k in FORMS if results[k]["pass"]), None),
    }


if __name__ == "__main__":
    if sys.argv[1:] == ["grade"]:
        print(json.dumps(choose(), allow_nan=False, indent=2))
    elif sys.argv[1:] == ["seal"]:
        for form in FORMS:
            folder = f.ROOT / Repeat(form).name
            folder.mkdir(exist_ok=False)
            obj = signature(form)
            full.dump(folder / "rules.json", obj)
            print(form, lab_plan.digest(obj))
    else:
        tok = preflight.check_tokenizer(Path(sys.argv[1]))
        for seed in [f.DISCOVERY, *f.SEEDS]:
            print(
                seed,
                tuple(lab_plan.digest(encode(seed, q, tok)[2]) for q in FORMS),
                flush=True,
            )
