"""Aggregate choices and numerical contrasts, with no prompt-level records."""

import json

from experiments.cale import full
from experiments.cale import pivot_portage as p
from experiments.cale.causal_stats import check
from experiments.cale.pivot_initials_view import decimal, hdr, line, test

TASKS = {"en": "영어", "ko": "한국어", "py": "Python", "max": "최댓값"}
ROLE = {
    "absent": "U 없음",
    "answer": "U 정답",
    "distractor": "U 반대 끝",
    "numeric": "숫자",
}


def value(x):
    return "–" if x is None else decimal(x)


def rows(d):
    check(d["tests"] == 161 and d["artifact"] == p.bundle.SHA, "tests or candidate")
    out = [
        "# 고정한 표현의 독립 적용 결과",
        "",
        "[연구 판정](PIVOT_PORTAGE.md) · [사전 설계](pivot_portage.py) · [집계](pivot_portage_report.py) · [검산](../../tests/test_cale_pivot_portage_report.py)",
        "",
        "각 행의 분모는 192개다. 원본에서 단독 정답이 아니었다가 개입으로 단독 정답이 되면 획득, 그 반대면 손실이다. U는 U가 단독 1위인 수다. 순위는 정답보다 높은 점수를 받은 토큰 수에 1을 더한 평균이다. 우위는 정답 점수에서 가장 높은 오답 점수를 뺀 평균이다. 안쪽은 첫 글자 다음 글자이며 최댓값 문제에서는 두 번째로 큰 숫자다.",
        "",
        "정방향은 uppercase에서 capital로 옮긴 평균을 더하고 역방향은 뺀다. 한국어와 최댓값은 정방향만 적용한다. 단어 목표는 실제 단어 교체 결과, 위치 목표는 두 위치에 평균을 더한 결과다. R은 제곱오차 감소 비율이다. 검정은 원본 성적 조건 적용 전 각 지표의 판정이다. –는 미통과 또는 계산 불가다. 둘 중 하나라도 빠진 문구 쌍은 공통 통과에 포함하지 않는다.",
    ]
    for key, row in zip(p.FRESH, d["rows"], strict=True):
        task, role, side = key
        check(key == tuple(row[k] for k in ("task", "role", "side")), "row order")
        acc = row["accuracy"]
        out.extend(
            [
                "",
                f"## {TASKS[task]} · {ROLE[role]} · {('정방향', '역방향')[side]}",
                "",
                f"원본 성적 기준 {test(acc['pass'])}. 두 묶음의 단독 정답은 {acc['byBlock'][0]}개와 {acc['byBlock'][1]}개다.",
                "",
                *hdr(
                    "개입",
                    "정답",
                    "동점",
                    "U",
                    "획득",
                    "손실",
                    "순위",
                    "우위",
                    "U−C",
                    "정답−안쪽",
                    "1위 변화 재현",
                ),
            ]
        )
        for k in p.ARMS:
            a = row["choices"][k]
            match = (
                f"{a['matched']}/{a['goalChanges']}" if a.get("goalChanges") else "–"
            )
            out.append(
                line(
                    k,
                    *(a[v] for v in ("won", "ties", "u", "gained", "lost")),
                    decimal(a["rank"]),
                    decimal(a["lead"]),
                    decimal(a["means"]["U-C"]),
                    decimal(a["means"]["gold-near"]),
                    match,
                )
            )
        out.extend(["", *hdr("목표와 지표", *p.ARMS[1:], "검정")])
        for kind, label in [("word", "단어"), ("site", "위치")]:
            for gap, z in row["metrics"].get(kind, {}).items():
                out.append(
                    line(
                        label + " " + gap,
                        *(value(z["values"][a]["value"]) for a in p.ARMS[1:]),
                        test(z["pass"]),
                    )
                )
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    doc = json.loads((p.ROOT / "pivot-portage.json").read_bytes())
    check(doc["spec"] == p.spec(), "inputs")
    full.atomic(p.ROOT / "PIVOT_PORTAGE_TABLES.md", rows(doc))
