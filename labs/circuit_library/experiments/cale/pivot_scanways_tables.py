"""Regenerate the complete 64-mask comparison tables from verified summaries."""

import json

from experiments.cale import full
from experiments.cale import pivot_scanways as p
from experiments.cale.causal_stats import check
from experiments.cale.pivot_initials_view import decimal, hdr, line


def flag(k):
    return " · ".join(("–", "끝", "앞", "둘")[(k >> j) & 3] for j in (0, 2, 4))


def rows(doc):
    check(doc["tests"] == 3648 and len(doc["parts"]) == 2, "predefined family")
    out = [
        "# 두 칸 전 합성곱과 누적 상태",
        "",
        "[연구 판정](PIVOT_SCANWAYS.md) · [설계](pivot_scanways.py) · [개입](pivot_scanways_gpu.py) · [독립 검산](../../tests/test_cale_pivot_scanways_audit.py)",
        "",
        "표의 세 칸은 순서대로 34·36·38층 입구에서 61번 상태가 63번에 도달할 때 열어 둔 경로다. ‘끝’은 63번 합성곱 출력만, ‘앞’은 그 전에 누적된 변화만, ‘둘’은 두 경로, ‘–’는 원본 경로다. 나머지 층은 원래 입력의 앞부분을 유지한다. 모든 경로에서 63번은 직전 층의 자기 출력을 이어받는다.",
        "",
        "N은 첫 줄바꿈을 유지하고 F는 첫 줄바꿈을 이미 교체했다. 각 배경에서 두 번째 줄바꿈까지 바꾼 일반 실행이 목표다. 안쪽은 한 칸 안의 글자, 반대는 목록 반대 끝이다. 재현은 두 문구의 정오가 서로 뒤집힌 쌍 중 두 단독 1위까지 같았던 수다. 추가 역전은 그 밖에서 생긴 정오 역전이다.",
        "",
        "## 같은 크기의 가중치 차단",
        "",
        "기준은 각 층에서 앞서 선택한 신호가 없는 경우다. 61번 상태만 바꿨을 때 마지막 필터 출력에서 달라진 채널 수다. 수치가 0이면 두 실행에서 해당 필터의 마지막 출력이 일치했다. 해당 층의 필터 가중치는 원본에서 따로 불러와 복원했다.",
        "",
        *hdr("층", "배경", "원본", "두 칸 전 차단", "세 칸 전 차단"),
    ]
    for layer, pair in zip(p.LEVELS, doc["taps"], strict=True):
        for bg, t in zip("NF", pair, strict=True):
            out.append(line(layer, bg, *t))
    out += [
        "",
        "## 모든 조건에 공통으로 통과한 조합",
        "",
        "두 문맥·두 배경·두 점수 차이의 여덟 조건이다. 숫자는 아래 전체 표의 조합 번호다. 비교 범위 밖의 경로는 닫아 둔다.",
        "",
        *hdr("목표", "비교 범위", "통과 번호"),
    ]
    for k, goal, mask in (
        ("natural", "일반 실행", "세 층"),
        ("no34", "일반 실행", "36·38층"),
        ("triple", "세 층 둘", "세 층"),
        ("pair", "36·38층 둘", "36·38층"),
    ):
        out.append(line(goal, mask, ", ".join(map(str, doc["common"][k])) or "없음"))
    out += [
        "",
        "## 경로별 평균 기여",
        "",
        "각 추가 순서 720가지에서 일반 실행에 대한 R의 증가량을 평균했다. 각 행의 합은 세 층의 여섯 경로를 모두 열었을 때의 R이다.",
        "",
        *hdr(
            "문맥", "배경", "비교", "34 끝", "34 앞", "36 끝", "36 앞", "38 끝", "38 앞"
        ),
    ]
    for i, part in enumerate(doc["parts"]):
        for bg, q in part["backgrounds"].items():
            for name, k in (("안쪽", "near"), ("반대", "far")):
                out.append(
                    line(
                        i + 1,
                        bg.upper(),
                        name,
                        *map(decimal, q["metrics"][k]["natural"]["phi"]),
                    )
                )
    for i, part in enumerate(doc["parts"]):
        for bg, q in part["backgrounds"].items():
            a = q["choices"]["base"]
            out += [
                "",
                f"## 문맥 {i + 1} · {bg.upper()}",
                "",
                "단독 정답은 3,072건 중 "
                + str(a["home"])
                + "건에서 "
                + str(a["won"])
                + "건으로 변했다. 목표 정오 역전은 "
                + str(a["reverse"])
                + "쌍이다. 통과 수는 이 표의 안쪽·반대 두 검정 묶음 중 해당 조합이 나머지 경로보다 우세한 수다. 빈칸은 원본 또는 전체 열림이다.",
                "",
                *hdr(
                    "번호",
                    "34 · 36 · 38",
                    "안쪽 R",
                    "반대 R",
                    "통과",
                    "정답",
                    "동점",
                    "재현",
                    "추가 역전",
                ),
            ]
            for k in range(64):
                r = q["choices"]["paths"][str(k)]
                m = [q["metrics"][name]["natural"] for name in ("near", "far")]
                out.append(
                    line(
                        k,
                        flag(k),
                        *[decimal(a["values"][str(k)]["value"]) for a in m],
                        sum(k in x["passed"] for x in m) if k not in (0, 63) else "",
                        r["won"],
                        r["ties"],
                        r["matched"],
                        r["new"],
                    )
                )
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    d = json.loads((p.ROOT / "pivot-scanways.json").read_bytes())
    check(d["spec"] == p.spec(), "inputs")
    full.atomic(p.ROOT / "PIVOT_SCANWAYS_TABLES.md", rows(d))
