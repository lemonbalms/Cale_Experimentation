"""Produce a reproducible numeric appendix without prompt, token or path data."""

import json

from experiments.cale import pivot_funnel_view as v
from experiments.cale.causal_stats import check

p = v.p
STAGES = (*v.r.TRACK, "arithmetic")
NAMES = {"late": "두 줄바꿈", "markers": "이웃 기호"}


def concordance(cases, key):
    """Separate fixed-rival signs from actual unique top-1 at both wordings."""
    rows = [t for t in cases if t["exact"]]
    counts = [0, 0]
    wins = 0
    for t in rows:
        truth = t["nativeGap"]["source"]
        for i, unit in enumerate(("nativeGap", "highGap")):
            pair = t[unit][key]
            counts[i] += int(all(a * b > 0 for a, b in zip(truth, pair, strict=True)))
        if key != "arithmetic":
            wins += int(
                t["winners"][key] == t["winners"]["source"] and not any(t["ties"][key])
            )
    return [len(rows), *counts, wins if key != "arithmetic" else "—"]


def event(d, native):
    cols = ["won", "gained", "lost", "ties", "oneChange", "reverse", "exact"]
    values = [d[k] for k in cols] + [d.get("shared", 0), d.get("mediated", 0)]
    check(all(type(i) is int and 0 <= i <= 3072 for i in values), "counts")
    check(
        d["won"] == native["won"] + d["gained"] - d["lost"]
        and d["oneChange"] + d["reverse"] <= native["asymmetric"]
        and d["exact"] <= d["reverse"]
        and values[-1] <= values[-2] <= d["reverse"],
        "balance",
    )
    return [*values[:-2], d.get("shared", "—"), d.get("mediated", "—")]


def line(*values):
    return "| " + " | ".join(map(str, values)) + " |"


def headings(*titles):
    return [line(*titles), line("---", *(["---:"] * (len(titles) - 1)))]


def render(doc):
    out = v.compact(doc)
    text = [
        "# 새 문항의 139조건과 과거 문항의 별도 검산",
        "",
        "[판정과 실험 방법](PIVOT_FUNNEL.md) · [집계 코드](pivot_funnel_tables.py)",
        "",
        "## 두 후보의 순서와 전체 어휘 1위",
        "",
        (
            "교체 전후 두 표현에서 단독 1위가 정확히 맞바뀐 쌍만 집계했다. "
            "각 열은 양쪽 표현이 모두 일치한 쌍 수다. 원래 정밀도와 마지막 내적 FP64는 "
            "정답과 고정한 오답의 점수 차이가 실제 교체 때와 같은 부호인지 비교한다. "
            "0은 제외한다. 전체 1위는 실제 교체 때와 같은 토큰이 각각 단독 1위인지 검사한다. "
            "출력 점수의 산술 합에는 두 후보의 차이만 있어 전체 순위를 매기지 않는다."
        ),
        "",
        *headings(
            "자료", "합산 위치", "대상", "원래 정밀도", "마지막 내적 FP64", "전체 1위"
        ),
    ]
    cohorts = [
        (str(i) + " " + NAMES[s], [t for t in c["cases"] if t["source"] == s])
        for i, c in enumerate(out["groups"], 1)
        for s in p.SITES
    ]
    cohorts.append(("과거 ② 두 줄바꿈", out["replay"]))
    for label, group in cohorts:
        for key in STAGES:
            text.append(line(label, key, *concordance(group, key)))
    text.extend(
        [
            "",
            "## 새 문항 전체의 정오 집계",
            "",
            (
                "문맥별 3,072개 입력이다. 단독 정답, 원본 대비 정답 증가·감소, 1위 동점은 입력 수다. "
                "나머지는 원본에서 한쪽만 맞은 쌍 중 정오가 한쪽만 바뀐 수, 양쪽이 뒤바뀐 수, "
                "두 1위가 정확히 교환된 수, 각 출발점의 교체와 같은 쌍에서 역전한 수다. "
                "마지막 열은 같은 쌍에서 단독 전달로 역전이 일어나고 원본 고정으로 사라지는 경우다. "
                "해당하지 않는 칸은 —로 표시했다. 한 쌍이 여러 행에 나올 수 있다."
            ),
            "",
            (
                "late는 두 줄바꿈, markers는 이웃 기호다. Only는 단독 전달, Stop은 원본 고정이다. "
                "나머지 변수와 위치는 [설계](pivot_funnel.py)와 [개입 코드](pivot_funnel_gpu.py)를 따른다."
            ),
        ]
    )
    for i, c in enumerate(doc["contexts"], 1):
        rows = c["decisions"]
        base = rows["native"]
        text.extend(
            [
                "",
                f"### 문맥 {i}",
                "",
                *headings(
                    "개입",
                    "정답",
                    "증가",
                    "감소",
                    "동점",
                    "한쪽 변화",
                    "역전",
                    "정확 교환",
                    "공통 역전",
                    "전달 및 차단",
                ),
            ]
        )
        for k in p.ARMS:
            text.append(line(k, *event(rows[k], base)))
    return "\n".join(text) + "\n"


if __name__ == "__main__":
    v.full.atomic(
        p.ROOT / "PIVOT_FUNNEL_TABLES.md",
        render(json.loads((p.ROOT / "pivot-funnel.json").read_bytes())),
    )
