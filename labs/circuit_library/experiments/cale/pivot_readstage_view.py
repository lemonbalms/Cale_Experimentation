"""Public, rounded summaries of intervening before versus after each operation."""

import json

from experiments.cale import pivot_readstage_report as r
from experiments.cale.pivot_readsplit_view import append, show, table, titles

p = r.p
LANG = {"ko": "한국어 원문", "ko2": "한국어 바꿔쓰기", "en": "영어"}
SITE = {
    "proj": "38 투영 뒤",
    "att38": "38 MLP 앞",
    "exit38": "38 출구",
    "att39": "39 MLP 앞",
    "exit39": "39 출구",
    "mixer": "혼합 뒤",
    "score": "점수 합",
}
RULE = {
    "pair": "두 묶음",
    "heads": "2·3 분리",
    "single": "평균·잔여 분리",
    "second": "2차까지",
    "third": "3차까지",
}


def metrics(d):
    return [q for cell in d["cells"] for q in cell["metrics"].values()]


def summary(d, rule, site):
    pred = d["choices"]["predictions"][rule][site]
    tests = metrics(d)
    name = site + "." + rule
    values = [m["scores"][name]["value"] for m in tests]
    return {
        "score": [min(values), max(values)],
        "pass": sum(name in m["passed"] for m in tests),
        "pred": pred,
    }


def span(v):
    return "~".join(show(x) for x in v)


def tup(items):
    return " / ".join(map(str, items))


def tabulate(doc):
    out = titles(
        "readstage",
        "합산 위치에 따른 점수와 실제 선택",
        "새 목록 768세트의 세 형태를 지시문별로 측정했다. 각 지시문에서 원래 정답이 단독 1위인 행만 행동 비교에 썼다. 점수 검정은 각 형태의 768세트를 모두 사용한다. 추가로 A가 들어 있는 목록은 첫 192세트에서만 평가했다.",
    )
    out += [
        "## 읽는 방법",
        "",
        "- 신호 번호는 1이 2·3번의 원래 출력, 2가 고정 평균, 4가 문항별 나머지, 8이 다른 30개 헤드의 변화다. 함께 쓰면 번호를 더한다. 1번에서 출발해 15번을 예측한다.",
        "- ‘점수 합’은 A가 정답을 넘는다고 예측하면 A 단독 1위를 예측한 것으로 간주한다. 이 행은 실제 선택을 계산하지 않는다. 다른 행은 합성한 상태로 모델의 나머지를 실행한다.",
        "- 일치 / 오탐 / 누락은 전체 개입에서 유발된 A 단독 1위를 기준으로 한다. 1위 불일치는 A 이외의 변경과 동점 전환도 포함하며, 동점끼리는 같게 처리한다. 점수 초과는 A가 정답만 넘었는지 비교한다.",
        "- 상태 오차비는 15번 대비 제곱오차의 합을 1번과 15번 사이 거리 제곱합으로 나눈 값이다. 상태 일치와 기록 14개 항목의 일치 수는 원본 정답 여부와 관계없이 2,304행을 모두 포함한다.",
        "- R은 1번 대비 점수 차이 제곱오차의 감소율이다. 통과는 세 형태에서 각각 정답과 B·C·D 평균을 기준으로 한 R의 절반 초과 검정 수다. 인접 위치 비교에서는 점수 오차가 더 작은 쪽을 센다.",
        "",
    ]
    for key, lang in LANG.items():
        d = doc["results"][key]
        c = d["choices"]
        out.extend(
            [
                f"## {lang}",
                "",
                f"원래 단독 정답 {c['eligible']}/{c['total']}건, 유발된 A 오답 {c['cases'][0]}건, 서로 다른 목록 {c['cases'][1]}세트. 192세트씩 나눈 네 묶음의 오답 수는 {tup(c['cohorts'])}건이다. 원본 자격은 {'충족' if d['eligible'] else '미충족'}이다.",
                "",
                *table(
                    [
                        "공식",
                        "합산 위치",
                        "R 범위",
                        "통과 / 6",
                        "A 일치 / 오탐 / 누락",
                        "1위 불일치",
                        "점수 초과 일치 / 오탐 / 누락",
                        "평균 절대 오차",
                        "상태 오차비",
                        "상태 일치",
                        "기록 일치",
                    ]
                ),
            ]
        )
        for rule, name in RULE.items():
            for site, label in SITE.items():
                h = summary(d, rule, site)
                z = h["pred"]
                choices = z.get("strict", z.get("forecast"))
                append(
                    out,
                    name,
                    label,
                    span(h["score"]),
                    h["pass"],
                    tup(choices[1:]),
                    z.get("allMismatch", ["—"])[0],
                    tup(z["gap"][1:]),
                    show(z["mae"]),
                    show(z.get("hiddenRatio")),
                    z.get("hiddenExact", "—"),
                    z.get("recordsExact", "—"),
                )
        out.extend(
            [
                "",
                f"### {lang}에서 신호별 작동",
                "",
                "정답 복구는 전체 개입으로 A를 선택한 사례 중 정답으로 돌아온 수다. 새 손실은 원본과 전체 개입에서 모두 정답이던 사례를 틀리거나 동점으로 만든 수다.",
                "",
                *table(
                    [
                        "신호",
                        "A 오답",
                        "원래 유발 사례와 일치",
                        "추가 A",
                        "정답 복구",
                        "새 손실",
                        "동점",
                        "전체와 1위 불일치",
                    ]
                ),
            ]
        )
        for name in (*p.GRID, "h2", "h3", "rot", "rotRest"):
            z = c["factors"][name]
            append(
                out,
                name,
                *(z[k][0] for k in ("lost", "same", "extraA", "rescued", "new")),
                z["ties"],
                z["allMismatch"][0],
            )
        out.extend(
            [
                "",
                f"### {lang}에서 앞 단계 우세 / 뒤 단계 우세",
                "",
                "같은 공식으로 연속하는 두 단계에서 예측했다. 각 숫자는 여섯 조건 중 통과한 수다.",
                "",
                *table(
                    [
                        "공식",
                        *(SITE[b] + " → " + SITE[a] for b, a in r.pairwise(r.STAGES)),
                    ]
                ),
            ]
        )
        all_cells = metrics(d)
        for rule, label in RULE.items():

            def counts(a, b, name=rule, tests=all_cells):
                return sum(f"{name}.{a}>{b}" in x["passed"] for x in tests)

            append(
                out,
                label,
                *(f"{counts(a, b)} / {counts(b, a)}" for a, b in r.pairwise(r.STAGES)),
            )
        out.extend(
            [
                "",
                f"### {lang}에서 공식 및 방향 비교",
                "",
                "왼쪽 공식의 점수 제곱오차가 오른쪽보다 작다고 판정한 수다. 마지막 열은 7번을 목표로 하고 나머지 열은 15번을 목표로 한다.",
                "",
                *table(["조건", *(str(i) for i in range(1, 4)), "합계 / 6"]),
            ]
        )
        for test in [
            *(f"{a}>{b}" for a, b in r.FACTOR),
            "3>rot@7",
            *(f"{site}.{a}>{b}" for site in r.STAGES for a, b in r.COMPARE),
        ]:
            hits = [
                sum(test in q["passed"] for q in t["metrics"].values())
                for t in d["cells"]
            ]
            append(out, test, *hits, sum(hits))
        out.append("")
    out += [
        "## A가 실제로 있는 대조 문항",
        "",
        "마지막 열은 전체 개입 후 A 단독 1위 건수에서 원본의 건수를 뺀 값이다.",
        "",
        *table(["지시·A 위치", "원본 단독 정답", "전체 개입 단독 정답", "A 선택 증감"]),
    ]
    for q in doc["controls"]:
        append(out, " · ".join(q["role"]), q["original"], q["shifted"], q["changeA"])
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    data = json.loads((p.ROOT / "pivot-readstage.json").read_bytes())
    (p.ROOT / "PIVOT_READSTAGE_TABLES.md").write_text(tabulate(data))
