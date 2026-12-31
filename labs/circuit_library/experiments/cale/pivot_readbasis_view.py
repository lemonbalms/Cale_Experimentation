"""Aggregate reports for independent different-wording and direction tests."""

import json
from pathlib import Path

from experiments.cale.pivot_readsplit_view import append, show, table, titles

ROOT = Path(__file__).resolve().parent
GROUPS = (("ko", 0), ("ko2", 10), ("en", 5))
GROUP_LABELS = {"ko": "한국어 원문", "ko2": "한국어 바꾼 문구", "en": "영어"}


def span(rows, kind, k):
    values = [m[kind][k]["value"] for row in rows for m in row["metrics"].values()]
    return "—" if None in values else f"{min(values):.4f} ~ {max(values):.4f}"


def pair(v):
    return " / ".join(map(str, v))


def tabulate(doc):
    out = titles(
        "readbasis",
        "보관한 헤드 변화 방향과 문구별 재현",
        "64개 추출 문항은 이 표에서 제외했다. 각 형태는 새 192집합이다. 변화의 에너지는 제곱합이다. 평행 비중은 2·3번 헤드의 실제 변화 중 저장한 방향에 평행한 성분이 차지하는 에너지 비율이다. 평균 R은 각 문항의 변화 대신 평균을 썼을 때 활성값 자체의 복원율이다. 배율은 평균 방향을 따라 실제 변화가 얼마나 컸는지 나타낸다.",
    )
    out += [
        "## 투영 전의 표현과 원래 성적",
        "",
        *table(
            [
                "문구·형태",
                "원래 정답",
                "전체 개입 정답",
                "A 오답",
                "평행 비중",
                "평균 R",
                "배율 2.5% / 중앙 / 97.5%",
                "기준 충족",
            ]
        ),
    ]
    for row in doc["rows"]:
        z = row["choices"]
        append(
            out,
            row["task"] + " " + row["role"],
            z["native"]["won"],
            z["m63"]["won"],
            z["m63"]["lostA"],
            show(row["fraction"]),
            show(row["meanR"]),
            pair([show(v) for v in row["scale"]]),
            "예" if row["accuracy"]["pass"] else "아니요",
        )
    out += [
        "",
        "## 최종 점수 차이의 복원율",
        "",
        "48은 38층 마지막 입력과 39층 앞부분이 바뀐 상태다. 여기에 실제 2·3번 변화만 보낸 효과를 기준으로 R을 구했다. 역방향은 전체 개입에서 2·3번 변화분만 되돌린 상태가 목표다. D는 변화분만 되돌리거나 헤드 전체를 끊었을 때 원래 개입 효과의 제곱합 감소율이다. 순위는 16쌍의 저장 평균을 각각 48에 더해 전체 출력을 근사한 결과다.",
        "",
        *table(
            [
                "조건",
                "저장 평균 R",
                "회전 R",
                "평행 R",
                "수직 R",
                "평균 빼기 R",
                "평행 빼기 R",
                "변화만 D",
                "차단 D",
                "순위",
            ]
        ),
    ]
    for row in doc["rows"]:
        for k, m in row["metrics"].items():
            outkeys = (
                [
                    ("forward", i)
                    for i in ("mean.p2.1", "meanrot.1", "project.1", "perp.1")
                ]
                + [("reverse", i) for i in ("remove.p2.1", "removeproj.1")]
                + [("cuts", i) for i in ("rest.p2", "drop.p2")]
            )
            append(
                out,
                row["task"]
                + " "
                + row["role"]
                + " "
                + ("정답" if k == "A-gold" else "참조"),
                *[show(m[typ][name]["value"]) for typ, name in outkeys],
                m["rank"],
            )
    for lang, index in GROUPS:
        rows = doc["rows"][index : index + 3]
        tab = doc["joint"][lang]
        c = tab["choices"]
        out += [
            "",
            f"## {GROUP_LABELS[lang]} · A 없는 세 형태",
            "",
            f"원래 단독 정답은 {c['baseline']}/576건이다. 이 중 {c['aLoss']}건이 전체 개입에서 A로 바뀌었다. 서로 다른 목록 {c['sets']}개에 해당한다. 복구는 이 문항에서 정답이 다시 단독 1위가 된 경우다. 새 손실은 원본과 전체 개입에서 모두 맞힌 답을 잃은 경우다.",
            "",
            *table(
                [
                    "개입",
                    "정답 복구",
                    "그중 고유 집합",
                    "A 유지",
                    "새 손실",
                    "원본 차단 손실",
                ]
            ),
        ]
        for k, name in (
            ("rest.p2", "변화만 되돌림"),
            ("drop.p2", "두 헤드 차단"),
            ("remove.p2", "저장 평균 뺌"),
        ):
            x = c["cuts"][k]
            append(
                out,
                name,
                x["rescued"],
                x["sets"],
                x["remaining"],
                x["new"],
                x["nativeLost"] if k.startswith("drop") else "—",
            )
        out += [
            "",
            "### 같은 크기 대조",
            "",
            "R과 D는 여섯 점수 조건의 범위다. 복구는 변화분만 되돌림 / 전체 차단 / 저장 평균을 뺀 결과 순서다.",
            "",
            *table(
                [
                    "헤드",
                    "전체 출력에 대한 평균 R",
                    "변화만 D",
                    "차단 D",
                    "정답 복구",
                    "원본 손실",
                ]
            ),
        ]
        for j in range(0, 32, 2):
            k = f"p{j}"
            append(
                out,
                f"{j}–{j + 1}",
                span(rows, "directions", k),
                span(rows, "cuts", f"rest.{k}"),
                span(rows, "cuts", f"drop.{k}"),
                pair(
                    [
                        c["cuts"][a + "." + k]["rescued"]
                        for a in ("rest", "drop", "remove")
                    ]
                ),
                c["cuts"]["drop." + k]["nativeLost"],
            )
        out += [
            "",
            "### A와 정답의 점수 차이를 더해 예측",
            "",
            "실제 초과 / 일치 / 추가 / 누락 순서다. 첫 행은 A 단독 1위와 대조한다. 그 아래는 A가 정답보다 높은지만 대조한다. 숫자 행은 초기 점수 차이를 맞춘 가상 출력이다.",
            "",
            *table(["대조 기준", "2, 3, 나머지", "2·3 쌍과 나머지"]),
        ]
        for i in ("strict", "raw", 2, 3, 4, 5, 6):
            a = []
            for key in ("separate", "p2"):
                r = tab["additive"]["result"][key]
                a.append(
                    pair(
                        tab["predictions"][key]["strict"]
                        if i == "strict"
                        else r["raw"]
                        if i == "raw"
                        else r["adjusted"][i - 2]
                    )
                )
            append(out, {"strict": "단독 1위", "raw": "정답 초과"}.get(i, i), *a)
    return "\n".join(out) + "\n"


def main(root):
    doc = json.loads((root / "pivot-readbasis.json").read_bytes())
    (root / "PIVOT_READBASIS_TABLES.md").write_text(tabulate(doc))


if __name__ == "__main__":
    main(ROOT)
