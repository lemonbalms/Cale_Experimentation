"""Aggregate only, with controls kept apart from the two Korean replication tests."""

import json

from experiments.cale import pivot_routesplit_report as r
from experiments.cale.pivot_readsplit_view import append, show, table, titles

p = r.p
LANG = {"ko": "한국어 원문", "ko2": "한국어 바꿔쓰기", "en": "영어"}
RULE = {"heads": "2·3 분리", "second": "2차"}
SITE = {
    "pre": "혼합 앞",
    "mix": "혼합 뒤",
    "expert": "전문가 출력",
    "mlp": "두 출력 합산",
    "inject": "잔차에 더할 값",
    "exit": "38층 출구",
    "fixed": "번호·비율 고정",
    "ids": "번호 고정",
    "weights": "순위별 비율 고정",
    "mix1": "기준 경로로 혼합",
    "fixed1": "기준 경로 고정",
}


def metrics(q):
    return [m for c in q["cells"] for m in c["metrics"].values()]


def bounds(q, which, key):
    values = [m[which][key]["value"] for m in metrics(q)]
    return min(values), max(values)


def passes(q, key):
    return sum(key in m["passed"] for m in metrics(q))


def fmt(z):
    return " / ".join(map(str, z))


def span(z):
    return "~".join(show(x) for x in z)


def tabulate(doc):
    out = titles(
        "routesplit",
        "38층의 전문가 선택과 두 헤드의 가중치를 따로 바꾼 결과",
        "주 분석은 각 문구에서 768개 목록 세트의 세 형태다. 1위는 전체 어휘에서 판정한다. A가 없는 목록에서 원래 단독 정답이었던 경우만 오답 복구와 선택 비교에 포함했다.",
    )
    out.extend(
        [
            "## 읽는 방법",
            "",
            "- R은 1번 조건의 점수 오차에 비해 전체 개입 15번을 얼마나 복원했는지 나타낸다. D는 원본과 15번의 점수 차이가 열을 차단한 뒤 얼마나 줄었는지 나타낸다. 둘 다 제곱오차를 사용한다. 음수이면 오차가 커졌다.",
            "- 점수 검정은 세 형태별 A 대 정답, A 대 B·C·D 평균의 여섯 조건에서 센다. 표의 범위는 여섯 점 추정치의 최솟값과 최댓값이다. 구간은 마지막에 제시한다.",
            "- 번호·비율 고정은 각 부분 실행에서 혼합 뒤 합성 상태의 전문가 8개와 배합 비율을 사용한다. 기준 경로는 1번의 전문가 선택과 배합 비율이다. 비율은 순위대로 바꾼다.",
            "- p2는 2·3번 헤드에 해당하는 출력 투영 열 256개다. 다른 짝도 같은 수의 열을 차단했다. 정답 수는 2,304개 전체에서 센다. 추가 손실은 원래와 전체 개입 모두에서 정답이던 경우다.",
            "",
        ]
    )
    for lang, title in LANG.items():
        q = doc["results"][lang]
        c = q["behavior"]
        out.extend(
            [
                f"## {title}",
                "",
                f"원본 정답 {c['correct']}건, 개입 뒤 {c['after']}건. A 오답 {c['cases'][0]}건은 목록 {c['cases'][1]}세트에서 발생했다. 네 묶음의 수는 {fmt(c['cohorts'])}건이다. 1위 동점은 {c['ties']}건이다.",
                "",
                f"정답 복구는 고정 평균을 뺐을 때 {c['restored']['13'][0]}건, 변화분을 뺐을 때 {c['restored']['9'][0]}건, 두 헤드를 끊었을 때 {c['restored']['8'][0]}건이다.",
                "",
                *table(
                    [
                        "열 차단",
                        "D 범위",
                        "p2 우세 / 6",
                        "복구",
                        "A 잔존",
                        "동점",
                        "추가 손실",
                        "차단 원본 정답",
                        "차단 개입 정답",
                        "원본 손실",
                        "96개당 최대 손실",
                        "복구 우세 p",
                    ]
                ),
            ]
        )
        for k in p.PAIRS:
            z = c["heads"][k]
            append(
                out,
                k,
                span(bounds(q, "D", k)),
                passes(q, "p2>" + k) if k != "p2" else "—",
                z["rescued"][0],
                z["remaining"][0],
                z["ties"],
                z["new"][0],
                z["cleanWins"],
                z["shiftWins"],
                z["cleanLoss"][0],
                z["worst"],
                f"{c['tests'][k]['p']:.5g}" if k != "p2" else "—",
            )
        out.extend(
            [
                "",
                f"p2의 D 절반 초과 검정은 {passes(q, 'p2')}/6, 원본 보존 기준은 {'통과' if c['heads']['p2']['safe'] else '미통과'}다. 복구 우세는 p2 복구 수가 해당 짝보다 많은지 비교한 단측 검정이다.",
                "",
                f"### {title}의 합산 위치",
                "",
                *table(
                    [
                        "공식",
                        "합산·고정 위치",
                        "R 범위",
                        "절반 초과 / 6",
                        "A 일치 / 오탐 / 누락",
                        "1위 불일치",
                        "동점",
                        "평균 절대 오차",
                    ]
                ),
            ]
        )
        for rule, label in RULE.items():
            for site, desc in SITE.items():
                z = c["stages"][rule]["rows"][site]
                key = rule + "." + site
                append(
                    out,
                    label,
                    desc,
                    span(bounds(q, "R", key)),
                    passes(q, key),
                    fmt(z["A"][1:]),
                    z["mismatch"][0],
                    z["ties"],
                    show(z["mae"]),
                )
        out.extend(
            [
                "",
                f"### {title}에서 경로를 고정한 효과",
                "",
                "각 수치는 A−정답 점수 차이의 평균 절대 오차다. 비교 기준은 혼합 뒤 한꺼번에 계산한 값이다. 마지막 열에서만 1번 경로를 양쪽 모두에 적용한다. 한 부분 실행이라도 선택 집합이 달라지면 집합 변경, 집합은 같고 번호 순서만 다르면 순서 변경으로 센다.",
                "",
                *table(
                    [
                        "공식",
                        "구분",
                        "항목",
                        "비율 변경",
                        "원래 오차",
                        "번호만",
                        "비율만",
                        "둘 다",
                        "기준 경로",
                    ]
                ),
            ]
        )
        for rule, label in RULE.items():
            for key, desc in zip(
                ("all", "changed", "reordered", "same"),
                ("전체", "집합 변경", "순서 변경", "순서도 동일"),
                strict=True,
            ):
                z = c["stages"][rule]["groups"][key]
                append(
                    out,
                    label,
                    desc,
                    z["rows"][0],
                    z["weightChanges"][0],
                    *(
                        show(z[k])
                        for k in ("expert", "ids", "weights", "fixed", "fixed1")
                    ),
                )
        out.extend(
            [
                "",
                f"### {title}의 단계별 오차 비교",
                "",
                "왼쪽이 더 작은 오차를 보이는지 검정한 통과 수다. @mix는 혼합 뒤, @15와 접미어가 없는 비교는 전체 개입이 목표다. fixed1@mix1은 기준 경로로 고정한 쌍과 원래 쌍의 오차를 비교한다.",
                "",
                *table(["비교", "2·3 분리 / 6", "2차 / 6"]),
            ]
        )
        for key in sorted(metrics(q)[0]["tests"]):
            if key.startswith("heads.") and key[6:] not in SITE:
                append(out, key[6:], *(passes(q, k + "." + key[6:]) for k in RULE))
        out.append("")
    out.extend(
        [
            "## A가 포함된 대조 문항",
            "",
            "첫 묶음의 192개 목록에서 정답 수 / A 선택 수다.",
            "",
            *table(
                ["문구·위치", "원래", "개입", "원래에서 열 차단", "개입에서 열 차단"]
            ),
        ]
    )
    for row in doc["controls"]:
        append(
            out,
            " · ".join(row["role"]),
            *(fmt(row["counts"][k]) for k in ("native", "15", "clean.p2", "high.p2")),
        )
    out.extend(
        [
            "",
            "## 주요 추정치의 95% 구간",
            "",
            "조건별로 점 추정치와 10,000회 대응 재표집한 구간이다.",
            "",
        ]
    )
    for kind, name in (
        ("D", ["p2"]),
        (
            "R",
            [
                f"{k}.{s}"
                for k in RULE
                for s in ("pre", "mix", "expert", "exit", "fixed")
            ],
        ),
    ):
        out.extend(table(["조건", *name]))
        for lang, title in LANG.items():
            for i, c in enumerate(doc["results"][lang]["cells"]):
                for metric, m in sorted(c["metrics"].items()):
                    row = m[kind]
                    append(
                        out,
                        f"{title} · {p.PRIMARY[i][1]} · {metric}",
                        *(
                            f"{show(row[k]['value'])} [{span(row[k]['interval'])}]"
                            for k in name
                        ),
                    )
        out.append("")
    return "\n".join(out).rstrip() + "\n"


if __name__ == "__main__":
    data = json.loads((p.ROOT / "pivot-routesplit.json").read_bytes())
    (p.ROOT / "PIVOT_ROUTESPLIT_TABLES.md").write_text(tabulate(data))
