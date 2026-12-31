"""Aggregate tables for the locked event, real column cuts and routing controls."""

import json

from experiments.cale import pivot_routeatom_report as r
from experiments.cale.pivot_readsplit_view import append, show, table, titles

p = r.p
LANG = {"ko": "한국어 원문", "ko2": "한국어 바꿔쓰기", "en": "영어"}
DISPLAY = {
    "second.mix": "2차 · 혼합 뒤",
    "second.mix1": "2차 · 기준 경로",
    "heads.mix1": "분리 · 기준 경로",
    "heads.mix": "분리 · 혼합 뒤",
    "heads.weights": "기존 번호",
    "member": "집합 교체",
    "order": "순서 교체",
    "heads.fixed": "둘 다 교체",
    "altMember": "역매칭 · 집합",
    "altOrder": "역매칭 · 순서",
}
LABELS = {
    "all": "전체",
    "none": "교체 없음",
    "single": "한 곳",
    "several": "두 곳 이상",
}


def metrics(q):
    return [m for c in q["cells"] for m in c["metrics"].values()]


def passes(q, k):
    return sum(k in m["passed"] for m in metrics(q))


def span(values):
    z = [v for v in values if v is not None]
    return "—" if not z else show(min(z)) + "~" + show(max(z))


def fmt(z):
    return " / ".join(map(str, z))


def tabulate(d):
    out = titles(
        "routeatom",
        "독립 문항에서의 재구성과 개별 전문가 교체",
        "각 문구는 768개 목록을 세 형태로 제시한 2,304개 입력이다. A가 포함된 별도 대조는 마지막 표에서 보고한다. 번호는 0부터 센다.",
    )
    out.extend(
        [
            "",
            "## 판정 방법",
            "",
            "- 기본 예측은 2차 · 혼합 뒤다. 원래 단독 정답에서 발생한 A 단독 1위를 대상으로 일치, 오탐, 누락을 센다. 1위 불일치는 동점 상태로 진입하거나 빠져나오는 경우도 포함한다.",
            "- R은 1번에 비해 15번을 예측하는 점수 제곱오차가 줄어든 비율이다. D는 원본과 15번 사이의 제곱 차이가 출력 투영 열을 0으로 바꾼 뒤 줄어든 비율이다.",
            "- 범위는 세 형태별 두 점수 차이의 최솟값과 최댓값이다. 각 검정은 단측 대응 부호검정과 여덟 묶음 평균 조건을 함께 요구한다. 영어는 따로 판단한다.",
            "- 전문가 비율은 순위마다 고정했다. 번호를 맞춰 가는 중간 단계에서 집합과 순서를 구분했다. @혼합은 부분 실행을 합친 입력으로 전문가를 한 번 실행한 값을 비교 기준으로 쓴다. @전체는 개입 15번이 기준이다.",
            "- 평균 오차는 A와 정답의 점수 차이에 대한 평균 절대 오차다. 선택 통계는 원본 단독 정답을 대상으로, 점수 검정은 해당 형태 전체에서 한다.",
        ]
    )
    for lang, title in LANG.items():
        q = d["results"][lang]
        e = q["lesions"]
        out.extend(
            [
                "",
                f"## {title}",
                "",
                f"단독 정답은 원본 {q['correct'][0]}건, 개입 {q['correct'][1]}건이다. 원본 적격 기준은 {'통과' if q['eligible'] else '미통과'}다. 유발한 A 오답 {q['A'][0]}건은 목록 {q['A'][1]}세트에서 나왔다. 네 묶음의 발생 수는 {fmt(q['cohorts'])}건이고 개입 뒤 동점은 {q['ties'][0]}건이다.",
                "",
                *table(
                    [
                        "예측",
                        "A 일치 / 오탐 / 누락",
                        "1위 불일치",
                        "그중 동점 전환",
                        "전체 2,304건의 1위 불일치",
                        "평균 오차",
                        "R 범위",
                        "R 절반 초과 / 6",
                    ]
                ),
            ]
        )
        for k, label in DISPLAY.items():
            z = q["predictions"][k]
            append(
                out,
                label,
                fmt(z["A"][1:]),
                z["wrong"][0],
                z["tieChanges"][0],
                z["wrongAll"][0],
                show(z["mae"]),
                span([m["R"][k]["value"] for m in metrics(q)])
                if k in metrics(q)[0]["R"]
                else "—",
                passes(q, k) if k in p.PREDICT else "—",
            )
        out.extend(
            [
                "",
                f"### {title}의 실제 열 차단",
                "",
                "h2와 h3은 단일 헤드, p 뒤의 숫자는 두 헤드 중 첫 번호다. 원본 손실은 원래 맞힌 답을 차단으로 잃은 경우다. 추가 손실은 원본과 개입에서 모두 맞힌 답을 개입 상태에서 차단해 잃은 경우다. 우세는 p2가 해당 차단보다 큰 효과를 보였는지 검정했다.",
                "",
                *table(
                    [
                        "차단",
                        "정답 복구",
                        "A 잔존",
                        "동점",
                        "원본 손실",
                        "96개당 최대",
                        "추가 손실",
                        "D 범위",
                        "D 절반 초과 / 6",
                        "p2 점수 우세 / 6",
                        "p2 복구 우세 p",
                    ]
                ),
            ]
        )
        for k in r.CUTS:
            z = e["cuts"][k]
            append(
                out,
                k,
                z["rescues"][0],
                z["remaining"][0],
                z["ties"][0],
                z["loss"][0],
                z["worst"],
                z["extra"][0],
                span([m["D"][k]["value"] for m in metrics(q)]),
                passes(q, k) if k in ("p2", "h2", "h3") else "—",
                passes(q, "p2>" + k) if k != "p2" else "—",
                format(e["tests"]["p2>" + k]["p"], ".5g") if k != "p2" else "—",
            )
        out.extend(
            [
                "",
                *table(
                    [
                        "단일 헤드 비교",
                        "점수 우세 / 6",
                        "복구 차이 양 / 음 세트",
                        "복구 우세 p",
                        "복구 우세 통과",
                    ]
                ),
            ]
        )
        for key in ("h2>h3", "h3>h2"):
            t = e["tests"][key]
            append(
                out,
                key,
                passes(q, key),
                fmt([t["positive"], t["negative"]]),
                format(t["p"], ".5g"),
                "예" if t["pass"] else "아니요",
            )
        out.extend(
            [
                "",
                "복구 조합은 왼쪽부터 2번 차단, 3번 차단, 동시 차단으로 정답이 됐는지 표시한다. 1은 정답 복구, 0은 미복구다. 세트 수는 행 사이에 겹칠 수 있다.",
                "",
                *table(["조합", "건수", "세트 수"]),
            ]
        )
        for key, z in sorted(e["union"].items()):
            append(out, key, *z)
        out.extend(
            [
                "",
                f"### {title}의 전문가 교체",
                "",
                "각 값은 @혼합의 평균 오차와 단독 1위 또는 동점 여부가 달라진 수다. 같은 전문가 집합 안에서도 순서가 달라질 수 있다.",
                "",
                *table(["교체 수", "입력", *(DISPLAY[k] for k in r.ROUTES)]),
            ]
        )
        for k, label in LABELS.items():
            g = q["groups"][k]
            append(
                out,
                label,
                g["rows"][0],
                *(
                    show(g["routes"][s]["mae"])
                    + " / "
                    + str(g["routes"][s]["different"][0])
                    for s in r.ROUTES
                ),
            )
        out.extend(
            [
                "",
                "왼쪽의 제곱오차가 오른쪽보다 작다는 검정을 통과한 점수 조건 수다.",
                "",
                *table(["왼쪽", "오른쪽", "@혼합 / 6", "@전체 / 6"]),
            ]
        )
        for a, b in r.EDGES:
            append(
                out,
                DISPLAY[a],
                DISPLAY[b],
                *(passes(q, f"{a}>{b}@{k}") for k in r.TARGETS),
            )
        out.extend(
            [
                "",
                "두 곳 이상 교체한 입력만 사용했다. 1개씩 적용해 얻은 점수 변화를 합산하거나, 전부 바꾼 뒤 1개씩 되돌린 변화를 합산했다. R은 각 방향에서 아무것도 바꾸지 않을 때의 제곱오차가 줄어든 비율이다. 각 96개 목록에서 목표가 변한 사례가 10건 이상이어야 검정에 포함한다.",
                "",
                *table(
                    [
                        "형태",
                        "점수",
                        "두 곳 이상",
                        "묶음별 최소 유효",
                        "적격",
                        "1개씩 R",
                        "1개씩 통과",
                        "되돌림 R",
                        "되돌림 통과",
                    ]
                ),
            ]
        )
        for j, c in enumerate(q["cells"]):
            for mode in ("gold", "BCD"):
                v = c["metrics"][mode]["superposition"]
                append(
                    out,
                    p.PRIMARY[j][1],
                    mode,
                    v["n"],
                    min(v["support"]),
                    "예" if v["eligible"] else "아니요",
                    *(
                        x
                        for k in ("one", "omit")
                        for x in (show(v[k]["R"]), "예" if v[k]["pass"] else "아니요")
                    ),
                )
        out.extend(
            [
                "",
                "원래 맞힌 입력에서 각 항·순위의 번호가 실제로 교체된 건수다. 순위는 1부터 표시한다. 점수는 해당 건당 평균 절대 변화다. 1위 변화와 동점은 일부 겹친다.",
                "",
                *table(
                    [
                        "항",
                        "순위",
                        "교체",
                        "적용 점수",
                        "1위 변화",
                        "동점",
                        "복원 점수",
                        "1위 변화",
                        "동점",
                    ]
                ),
            ]
        )
        for slot in p.SLOTS:
            term, rank = slot.split(".")
            z = q["slots"][slot]
            n = z["active"][0]
            append(
                out,
                term,
                int(rank) + 1,
                n,
                *(
                    x
                    for key in ("one", "omit")
                    for x in (
                        show(z[key]["shift"] / n if n else None),
                        z[key]["changes"][0],
                        z[key]["ties"][0],
                    )
                ),
            )
    out.extend(
        [
            "",
            "## 주요 추정치의 95% 구간",
            "",
            "점 추정치와 10,000회 대응 재표집 구간이다.",
            "",
            *table(
                [
                    "문구",
                    "형태",
                    "점수",
                    "2차 혼합 뒤 R",
                    "2차 기준 경로 R",
                    "분리 기준 경로 R",
                    "2번 D",
                    "3번 D",
                    "동시 D",
                ]
            ),
        ]
    )
    for lang, title in LANG.items():
        for j, c in enumerate(d["results"][lang]["cells"]):
            for mode in ("gold", "BCD"):
                v = c["metrics"][mode]
                nums = [v["R"][k] for k in p.PREDICT] + [
                    v["D"][k] for k in ("h2", "h3", "p2")
                ]
                append(
                    out,
                    title,
                    p.PRIMARY[j][1],
                    mode,
                    *(
                        show(t["value"]) + " [" + fmt(map(show, t["interval"])) + "]"
                        for t in nums
                    ),
                )
    keys = (
        "native",
        "15",
        "second.mix",
        "clean.h2",
        "clean.h3",
        "clean.p2",
        "high.h2",
        "high.h3",
        "high.p2",
    )
    out.extend(
        [
            "",
            "## A가 실제 목록에 있는 대조",
            "",
            "첫 묶음에서만 측정했다. 각 수치는 192건의 단독 정답 수 / A 선택 수다.",
            "",
            *table(["형태", *keys]),
        ]
    )
    for entry in d["controls"]:
        append(out, " · ".join(entry["role"]), *(fmt(entry["counts"][k]) for k in keys))
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    d = json.loads((p.ROOT / "pivot-routeatom.json").read_bytes())
    (p.ROOT / "PIVOT_ROUTEATOM_TABLES.md").write_text(tabulate(d))
