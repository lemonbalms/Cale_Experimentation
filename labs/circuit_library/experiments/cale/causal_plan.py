"""Frozen paired discovery, development and two held-out trials. Four choices throughout."""

import argparse
import json
import random
from pathlib import Path

from experiments.cale import full, lab_plan, preflight

GROUPS = ("math", "code", "intent", "topic")
TARGETS = GROUPS[:3]
PHASES = {"train": 24, "dev": 24, "a": 48, "b": 48}
BUDGETS = (128, 512, 2048)
METHODS = ("activation", "gradient")
SEEDS = (2903, 2909, 2917)
WIDTH = 512


def arithmetic(rng, phase, j, code):
    ko = j % 2 == 0
    style = (j // 2) % 2
    if not code:
        x, y, z = rng.sample(range(11, 90), 3)
        if style:
            x += 100
        value = x + y - z if not style else x - y + z
        exp = f"{x} + {y} - {z}" if not style else f"{x} - {y} + {z}"
        if phase == "b":
            op1, op2 = ("빼고", "더하면") if style else ("더하고", "빼면")
            v1, v2 = ("minus", "plus") if style else ("plus", "minus")
            q = (
                f"{x}에서 {y}만큼 {op1} {z}만큼 {op2}?"
                if ko
                else f"What is {x} {v1} {y} {v2} {z}?"
            )
        else:
            lead = {
                "train": ("계산하세요", "Calculate"),
                "dev": ("값을 구하세요", "Evaluate"),
                "a": ("계산 결과는", "Solve this expression"),
            }[phase][int(not ko)]
            q = f"{lead}: {exp} = ?"
        return q, [str(value)] + [
            str(value + d) for d in rng.sample([-10, -3, -2, -1, 1, 2, 3, 10], 3)
        ]
    vals = rng.sample(range(10, 99), 5)
    index = rng.randrange(1, 5)
    key = vals[-index] if not style else vals[::-1][index]
    name = {"train": "a", "dev": "z", "a": "seq", "b": "items"}[phase]
    expr = f"{name}[-{index}]" if not style else f"{name}[::-1][{index}]"
    lead = {
        "train": ("파이썬 출력은?", "What does Python print?"),
        "dev": ("파이썬 실행 결과는?", "Find the Python output."),
        "a": ("파이썬 코드가 출력하는 값은?", "Predict the following Python output."),
        "b": (
            "파이썬에서 마지막 줄에 나오는 수는?",
            "Which number appears on the last line in Python?",
        ),
    }[phase][int(not ko)]
    lines = f"{name} = {vals}\nprint({expr})"
    if phase == "b":
        lines = f"{name} = {vals}\nresult = {expr}\nprint(result)"
    return lead + "\n" + lines, [str(key)] + [
        str(v) for v in rng.sample([v for v in vals if v != key], 3)
    ]


def build(*, confirm=False):
    path = "causal_confirm.json" if confirm else "causal_ko.json"
    ko = json.loads(Path(__file__).with_name(path).read_text())
    ko["topic"] = [t.split() for t in ko["topic"]]
    rows = []
    offset = 0
    for pi, (phase, n) in enumerate(PHASES.items()):
        if confirm and phase in ("train", "dev"):
            continue
        for gi, g in enumerate(GROUPS):
            rng = random.Random((531142 if confirm else 920421) + pi * 49 + gi)
            labels = []
            for _ in range(n // 4):
                vals = list(range(4))
                rng.shuffle(vals)
                labels.extend(vals)
            orders = [rng.sample(range(4), 4) for _ in range(n // 4)]
            for j in range(n):
                if g in ("math", "code"):
                    q, choices = arithmetic(rng, phase, j, g == "code")
                    subset = "ko" if j % 2 == 0 else "en"
                else:
                    idx = orders[j // 4][j % 4]
                    term = ko[g][idx][offset + j // 4]
                    if g == "intent":
                        q = [
                            "다음 한국어 발화의 의도는? ",
                            "다음 말의 목적을 골라 주세요. ",
                            "이 사람이 하려는 일은? ",
                            "어떤 종류의 말인가요? ",
                        ][pi] + term
                        opts = (
                            [
                                "현재 화면 내용 확인",
                                "작업 취소 또는 중지",
                                "기기 조작 또는 앱 열기",
                                "일상 대화 또는 일반 상식",
                            ]
                            if phase != "b"
                            else [
                                "보이는 정보 파악",
                                "이전 요청 철회",
                                "컴퓨터 제어",
                                "잡담이나 지식 질문",
                            ]
                        )
                    else:
                        q = [
                            "다음 단어의 분류는? ",
                            "다음 낱말의 범주는? ",
                            "이 단어가 가리키는 대상은? ",
                            "어떤 종류의 낱말인가요? ",
                        ][pi] + term
                        opts = (
                            ["스포츠", "악기", "과일", "동물"]
                            if phase != "b"
                            else [
                                "운동 종목",
                                "음악 연주 도구",
                                "먹는 과실",
                                "동물의 이름",
                            ]
                        )
                    if confirm and g == "topic":
                        opts = (
                            ["교통수단", "의류", "가전제품", "문구류"]
                            if phase == "a"
                            else ["이동 수단", "입는 옷", "가정용 전기 기기", "학용품"]
                        )
                    choices = [opts[idx]] + [v for i, v in enumerate(opts) if i != idx]
                    subset = str(idx)
                gold = labels[j]
                truth = choices.pop(0)
                rng.shuffle(choices)
                choices.insert(gold, truth)
                rows.append(
                    {
                        "id": ("new-" if confirm else "") + f"{phase}-{g}-{j:03}",
                        "question": q,
                        "options": choices,
                        "gold": gold,
                        "group": g,
                        "phase": phase,
                        "subset": subset,
                    }
                )
        offset += n // 4
    if len({lab_plan.text(r) for r in rows}) != len(rows) or any(
        len(set(r["options"])) != 4 for r in rows
    ):
        raise ValueError("collision")
    return rows


def contract():
    return {
        "revision": preflight.REVISION,
        "digest": lab_plan.digest(build()),
        "phases": PHASES,
        "groups": list(GROUPS),
        "methods": list(METHODS),
        "channels_per_layer": list(BUDGETS),
        "random_seeds": list(SEEDS),
        "train": "RMS times down norm and gradient times activation on the four-way correct vs mean incorrect margin. Prefer task-specific channels.",
        "dev": "Maximize excess loss on target versus largest collateral loss. Paired by question. Penalize loss over 5 pp on a control. Tie-break using mean probability.",
        "test": "Lock before two new sets. Compare target drop to same layer/expert random masks, other tasks, individual and joint removal and restoration.",
        "criterion": "Each held-out set: target drop >=15 pp, excess over matched mean >=10 pp, off-target drops <=5 pp. Pooled paired intervals for specificity. Check actual recovery by patching.",
        "stop": "Run all six prespecified development settings per domain, two held-out panels, retain failures.",
    }


def freeze(root):
    root.mkdir(parents=True, exist_ok=True)
    p = root / "plan.json"
    expected = contract()
    if p.exists() and preflight.read(p) != expected:
        raise ValueError("changed trial")
    full.dump(p, expected)
    print("FROZEN", expected["digest"], flush=True)


def confirmation():
    new = build(confirm=True)
    old = build()
    if len(new) != 384 or {r["question"] for r in new} & {r["question"] for r in old}:
        raise ValueError("overlapping confirmations")
    return {
        "digest": lab_plan.digest(new),
        "prior": lab_plan.digest(old),
        "criterion": contract()["criterion"],
        "fresh": "New arithmetic and list draws, new Korean utterances, new topic categories. Same task templates.",
    }


def freeze_confirmation(root):
    if not (root / "refinement.json").exists() or (root / "policy.json").exists():
        raise ValueError("freeze followup before selection")
    dest = root / "confirm.json"
    doc = confirmation()
    if dest.exists() and preflight.read(dest) != doc:
        raise ValueError("confirmation changed")
    full.dump(dest, doc)
    print("CONFIRM", doc["digest"])


def rows(root, phase):
    if preflight.read(root / "plan.json") != contract():
        raise ValueError("invalid manifest")
    if (root / "refinement.json").exists() and phase not in ("dev", "train"):
        if phase != "a+b" or preflight.read(root / "confirm.json") != confirmation():
            raise ValueError("invalid followup")
        return build(confirm=True)
    return [r for r in build() if r["phase"] in phase.split("+")]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args()
    (freeze_confirmation if args.confirm else freeze)(args.root)
