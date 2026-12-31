"""Build aggregate tables and one offline viewer. No item rows in either."""

import json

from experiments.cale import full
from experiments.cale import pivot_initials_report as r
from experiments.cale.causal_stats import check

p = r.p


def line(*cells):
    return "| " + " | ".join(str(n) for n in cells) + " |"


def hdr(*titles):
    return [line(*titles), line("---", *(["---:"] * (len(titles) - 1)))]


def label(i):
    return f"{i // 4 + 1} {('list', 'sequence')[(i // 2) % 2]} {('첫', '끝')[i % 2]}"


def test(ok):
    return "통과" if ok else "–"


def decimal(n):
    return f"{n:.4f}"


def baseline(a):
    lines = [
        "# 31번 단어 교체와 위치별 복원",
        "",
        "[연구 판정](PIVOT_INITIALS.md) · [사전 기준](pivot_initials.py) · [개입](pivot_initials_gpu.py) · [독립 검산](../../tests/test_cale_pivot_initials_audit.py)",
        "",
        "각 조건은 새 192세트에서 파생된 768쌍이다. ①과 ②는 두 문맥이다. 표에서 u와 c는 지시문에 쓰인 uppercase와 capital을 나타낸다. U와 C는 목록에 없는 대문자 응답이다. 기준값은 A와 D의 평균 점수다.",
        "",
        "## 원본 비교",
        "",
        "차이는 u에서 c를 뺀 값이다. 구간은 세트 단위로 두 묶음에서 각각 재표집한 95% 구간이다. 부호검정은 0을 빼며, 각 행의 최종 표시는 세 점수 차이가 모두 양의 방향으로 검정을 통과한 경우다. 원본 성능 기준은 마지막 열에 분리했다.",
        "",
        *hdr(
            "조건",
            "U−C 변화",
            "하한",
            "상한",
            "U−기준 변화",
            "기준−C 변화",
            "양 / 음 세트",
            "세 비교",
            "성능",
        ),
    ]
    for i, cell in enumerate(a["cells"]):
        b = cell["baseline"]
        d = b["U-C"]["change"]
        counts = b["U-C"]["positive"]
        lines.append(
            line(
                label(i),
                *map(
                    decimal,
                    [
                        d["value"],
                        *d["interval"],
                        b["U-ref"]["change"]["value"],
                        b["ref-C"]["change"]["value"],
                    ],
                ),
                str(counts["positive"]) + " / " + str(counts["negative"]),
                test(cell["pass"]["positive"]),
                test(cell["pass"]["accuracy"]),
            )
        )
    lines += [
        "",
        "단독 정답만 센다. 변화 수는 두 응답이 모두 단독 1위이면서 서로 다른 경우다. U→C도 같은 기준이다.",
        "",
        *hdr(
            "조건",
            "u 정답",
            "c 정답",
            "u U",
            "u C",
            "c U",
            "c C",
            "u 동점",
            "c 동점",
            "변화",
            "U→C",
        ),
    ]
    for i, cell in enumerate(a["cells"]):
        z = cell["choices"]
        x, y = [s["native"] for s in z["sides"]]
        lines.append(
            line(
                label(i),
                x["won"],
                y["won"],
                x["U"][0],
                x["C"][0],
                y["U"][0],
                y["C"][0],
                x["ties"],
                y["ties"],
                x["goalChanges"],
                z["transitions"]["UC"],
            )
        )
    lines += [
        "",
        "## 다른 묶음에서 가져온 방향",
        "",
        "두 줄바꿈의 실제 교체까지 복원한 지수다. 각 행은 독립된 수신 묶음 96세트다. 축은 방향에 투영한 성분, 나머지는 직교 성분, 회전은 투영과 같은 크기인 대조군이다. 평균은 짝의 변화량을 참조하지 않고 주입했다. 기증 문항을 공유하므로 이 표에는 유의확률을 부여하지 않는다.",
        "",
        *hdr("조건", "출발", "묶음", "축", "나머지", "회전", "평균", "동시 기준"),
    ]
    for i, cell in enumerate(a["cells"]):
        for s, side in enumerate(cell["projection"]["reuse"]):
            for j, z in enumerate(side["blocks"][:2]):
                lines.append(
                    line(
                        label(i),
                        "uc"[s],
                        j + 1,
                        *(
                            decimal(z["values"][k])
                            for k in ("axis", "rest", "rotation", "mean")
                        ),
                        test(z["pass"]),
                    )
                )
    return lines


def routes(a):
    lines = [
        "",
        "## 층 및 위치 교체",
        "",
        "각 지수는 원래 단어에서 다른 단어로 바꾼 목표까지의 점수 차이 U−C를 기준으로 한다. word는 표시한 층 입구의 31번, 나머지는 34층 입구다. 보완은 다른 모든 위치를 바꾼 조건이다. 이 표의 통과 표시는 해당 방향과 조건에서만 적용된다. 대조는 late가 두 위치 대조보다도 큰지 표시한다.",
        "",
        "변화는 목표에서 원래 단독 1위가 다른 단독 1위로 바뀐 수다. 일치는 그중 목표의 답을 재현한 수, 신규는 목표에서 바뀌지 않았거나 동점인 쌍에서 새로 생긴 단독 1위 교체다.",
    ]
    for i, cell in enumerate(a["cells"]):
        for s, d in enumerate(cell["paths"]):
            lines += [
                "",
                f"### {label(i)} · {p.CUES[s]} → {p.CUES[1 - s]}",
                "",
                *hdr(
                    "조건",
                    "교체",
                    "보완",
                    "교체 통과",
                    "보완 통과",
                    "대조",
                    "정답",
                    "U",
                    "C",
                    "동점",
                    "변화",
                    "일치",
                    "신규",
                ),
            ]
            for k in (*r.PATCHES, *r.GEOM):
                v = d["values"]
                op = "~" + k
                row = cell["choices"]["sides"][s][k]
                lines.append(
                    line(
                        k,
                        decimal(v[k]["value"]),
                        decimal(v[op]["value"]) if op in v else "–",
                        test(k in d["passed"]),
                        test(op in d["passed"]),
                        test("specific" in d["passed"]) if k == "late" else "–",
                        row["won"],
                        row["U"][0],
                        row["C"][0],
                        row["ties"],
                        row["goalChanges"],
                        row["matched"],
                        row["new"],
                    )
                )
    return lines


def history(b):
    lines = [
        "",
        "## 과거 네 문항군의 동일 조건",
        "",
        "[개입 기준](pivot_initials_capsule.py) · [검산](../../tests/test_cale_pivot_initials_replay.py)",
        "",
        "② sequence 첫 글자에 해당하는 모든 사례를 다시 계산했다. 원래 uppercase의 전체 어휘 출력 해시를 확인했다. U가 없을 때와 전체를 구분한다. 전체 행에서는 U가 목록 안의 정답일 수 있다. ‘기존’은 uppercase에서 U가 단독 1위인 수다. 이후 열은 capital로 바꿨을 때의 변화다. 정답 증감은 모든 입력에서 센다.",
        "",
        *hdr(
            "대상",
            "문항군",
            "입력",
            "기존 U",
            "유지",
            "신규 U",
            "U→정답",
            "U→C",
            "U→동점",
            "정답 증가",
            "정답 감소",
        ),
    ]
    for part, k in [("U 없음", "absent"), ("전체", "all")]:
        for cohort, g in zip(
            (713, 720, 726, 732, "합계"), [*b[k]["groups"], b[k]["pooled"]], strict=True
        ):
            t = g["sides"][0]["choices"]
            z = t["donor"]
            lines.append(
                line(
                    part,
                    cohort,
                    g["n"],
                    t["native"]["U"],
                    *(
                        z[x]
                        for x in (
                            "kept",
                            "newU",
                            "oldCorrect",
                            "oldToC",
                            "oldTies",
                            "gained",
                            "lost",
                        )
                    ),
                )
            )
    lines += [
        "",
        "독립 문항에서 가져온 하나의 평균 벡터를 고정했다. 각 열은 두 줄바꿈을 실제로 교체했을 때의 U−C를 목표로 한 지수다. 마지막 세 열은 평균 벡터만 주입한 결과다. 전체 통과는 네 문항군의 양방향을 별도로 검사한다.",
        "",
        *hdr(
            "대상",
            "문항군",
            "출발",
            "평균",
            "회전",
            "음수",
            "축",
            "나머지",
            "평균 기준",
            "축 기준",
            "변화",
            "일치",
            "신규",
        ),
    ]
    for part, k in [("U 없음", "absent"), ("전체", "all")]:
        for cohort, g in zip(
            (713, 720, 726, 732, "합계"), [*b[k]["groups"], b[k]["pooled"]], strict=True
        ):
            for s, v in enumerate(g["sides"]):
                row = v["towardLate"]["mean"]
                lines.append(
                    line(
                        part,
                        cohort,
                        "uc"[s],
                        *(
                            decimal(v["values"]["late"][x])
                            for x in ("mean", "rotation", "negative", "axis", "rest")
                        ),
                        test(v["mean"]),
                        test(v["axis"]),
                        row["changes"],
                        row["matched"],
                        row["extra"],
                    )
                )
    return lines


def payload(a, b):
    out = []
    for cell in a["cells"]:
        out.append(
            {
                "native": cell["baseline"],
                "eligible": cell["pass"]["accuracy"],
                "geometry": cell["projection"],
                "sides": [
                    {
                        "values": {k: r["value"] for k, r in z["values"].items()},
                        "passed": z["passed"],
                        "choices": cell["choices"]["sides"][s],
                    }
                    for s, z in enumerate(cell["paths"])
                ],
            }
        )
    return {"cells": out, "history": {k: b[k] for k in ("absent", "all")}}


def render(a, b):
    template = (p.ROOT / "pivot-initials.html.in").read_text()
    check(template.count("__DATA__") == 1, "template")
    return template.replace(
        "__DATA__",
        json.dumps(
            payload(a, b), ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).replace("<", "\\u003c"),
    )


def build(root):
    a, b = [
        json.loads((root / f"pivot-initials{k}.json").read_bytes())
        for k in ("", "-replay")
    ]
    check(
        a["results"]["tests"] == 1808
        and len(a["cells"]) == 8
        and b["absent"]["pooled"]["n"] == 2318
        and b["all"]["pooled"]["n"] == 3072
        and b["direction"]["shards"] == a["directions"],
        "binding",
    )
    full.atomic(
        root / "PIVOT_INITIALS_TABLES.md",
        "\n".join(baseline(a) + routes(a) + history(b)) + "\n",
    )
    full.atomic(root / "pivot-initials.html", render(a, b))


if __name__ == "__main__":
    build(p.ROOT)
