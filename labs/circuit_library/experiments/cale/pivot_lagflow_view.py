"""Readable aggregate comparisons for the two causal directions."""

import json
from pathlib import Path

from experiments.cale.pivot_readsplit_view import append, show, table, titles

ROOT = Path(__file__).resolve().parent
ROUTES = {
    "lag": "61 자유",
    "key": "키만",
    "value": "값만",
    "layer36": "36층만",
    "m4": "38층만",
    "turn": "회전",
    "m5": "61 고정",
    "m10": "62 고정",
    "m15": "모두",
}
WAYS = {"forward": "정방향", "reverse": "역방향"}


def pairs(doc):
    return [
        (f"{i} · {bg.upper()}", v)
        for i, part in enumerate(doc["parts"], 1)
        for bg, v in part["backgrounds"].items()
    ]


def interval(score):
    a, b = score["interval"]
    return f"{score['value']:.3f} [{a:.3f}, {b:.3f}]"


def tally(rows, way, goal, key, metric):
    return sum(
        (row[way][goal]["routes"][key] if key else row[way][goal]["target"])[metric]
        for _, row in rows
    )


def tabulate(doc):
    rows = pairs(doc)
    out = titles(
        "lagflow",
        "두 입력을 교환한 결과",
        "정방향은 61번을 교체하기 전 출력에서 교체한 출력으로, 역방향은 그 반대다. N에서는 58번을 유지하고 F에서는 먼저 교체한다. 문맥과 배경별로 192집합에서 3,072개 입력을 만들었다. 같은 집합에서 나온 실행을 통계상 독립으로 세지 않았다.",
    )
    out += [
        "## 네 개의 곱으로 원래 필터를 다시 계산",
        "",
        "한 칸 전 가중치를 파일에서 읽었다. BF16 입력과 가중치를 FP32로 바꾸고 네 곱을 순서대로 합친 뒤 SiLU를 적용해 BF16으로 변환했다. 교환은 62번의 필터 입력에만 적용한다. 방향 일치는 교환한 변화와 두 입력을 모두 바꾼 변화의 코사인이다. 상대 오차는 재계산 오차의 길이를 실제 출력의 길이로 나눈 값이다.",
        "",
        *table(
            [
                "층·채널",
                "교환 위치",
                "전체 원소",
                "원래와 다른 원소",
                "방향 일치",
                "공동 변화로의 투영",
                "산식 불일치",
                "최대 절대 오차",
                "상대 오차",
            ]
        ),
    ]
    for z in doc["geometry"]:
        for m, t in enumerate(z["cells"]):
            append(
                out,
                str(z["layer"]) + " " + z["field"],
                ("없음", "61", "62", "둘 다")[m],
                z["elements"],
                t["changed"],
                show(t["cosine"]),
                show(t["projection"]),
                t["mismatches"],
                f"{t['maxAbs']:.5g}",
                f"{t['relativeError']:.4g}",
            )
    for way, label in WAYS.items():
        out += [
            "",
            f"## {label}의 점수 복원율 R",
            "",
            "전체 목표는 34층부터 이어진 원래 쌍의 반대쪽 출력이다. 국소 목표는 62번의 네 필터 입력만 모두 옮긴 출력이다. 자유 조건에서는 36층의 변화가 38층의 현재 입력에 계속 전달된다. 고정 조건에서는 38층의 현재 입력까지 지정한다. 대괄호는 10,000회 재표집한 95% 구간이다.",
            "",
            *table(
                [
                    "문맥·배경·경쟁자",
                    "전체 61 자유",
                    "회전",
                    "61 고정",
                    "62 고정",
                    "네 입력",
                    "국소 61 고정",
                    "국소 62 고정",
                    "국소 61 자유",
                ]
            ),
        ]
        for name, row in rows:
            for rival in ("near", "far"):
                t = row["metrics"][rival][way]
                a, b = (t[tag]["scores"] for tag in ("natural", "row"))
                append(
                    out,
                    name + " " + rival,
                    interval(a["lag"]),
                    *[show(a[k]["value"]) for k in ("turn", "m5", "m10", "m15")],
                    *[show(b[k]["value"]) for k in ("m5", "m10", "lag")],
                )
        out += [
            "",
            f"### {label} 단독 1위 변화",
            "",
            "기준과 목표가 서로 다른 단독 1위를 가질 때 같은 두 답을 재현해야 일치다. 추가는 목표에 이런 변화가 없을 때 새로 생긴 단독 1위 변화다. 일치에 실패한 문항이 모두 추가로 잡히지는 않는다.",
            "",
            *table(
                [
                    "교환",
                    "전체 변화",
                    "일치",
                    "추가",
                    "국소 변화",
                    "일치",
                    "추가",
                    "동점",
                ]
            ),
        ]
        for k, n in ROUTES.items():
            values = []
            for goal in ("natural", "row"):
                values.extend(
                    [
                        tally(rows, way, goal, "", "moves"),
                        tally(rows, way, goal, k, "matched"),
                        tally(rows, way, goal, k, "added"),
                    ]
                )
            append(out, n, *values, tally(rows, way, "natural", k, "ties"))
        out += [
            "",
            f"### {label}의 위치별 기여",
            "",
            "네 입력을 여는 24가지 순서에서 평균한 전체 목표 R의 증가량이다. 합은 네 입력을 모두 옮긴 R이다. 상호작용은 두 변화의 합과 결합 효과 차이의 길이를 전체 목표 변화의 길이로 나눈 값이다.",
            "",
            *table(
                [
                    "문맥·배경·경쟁자",
                    "36층 61",
                    "36층 62",
                    "38층 61",
                    "38층 62",
                    "61과 62 상호작용",
                    "자유와 고정 차이",
                ]
            ),
        ]
        for name, row in rows:
            for rival, m in row["metrics"].items():
                a = m[way]["natural"]
                append(
                    out,
                    name + " " + rival,
                    *map(show, a["average"]),
                    show(a["geometry"]["lagCurrent"]["interaction"]),
                    show(a["geometry"]["propagation"]),
                )
    out += [
        "",
        "## 양쪽 대비와 가중치 차단",
        "",
        "교환 T는 정·역방향 두 출력을 맞바꿔 원래 대비를 얼마나 복원했는지 나타낸다. 차단 D는 차단 전후 대비의 제곱합 감소율이다. 방향 감소와 복원은 각각 62번만 차단하거나 나머지를 차단한 채 62번만 되살린 효과를 원래 대비에 투영했다.",
        "",
        *table(
            [
                "문맥·배경·경쟁자",
                "61 자유 교환 T",
                "61 고정 교환 T",
                "62 차단 D",
                "모든 위치 차단 D",
                "방향 감소",
                "방향 복원",
                "상호작용",
            ]
        ),
    ]
    for name, row in rows:
        for rival, m in row["metrics"].items():
            q = m["paired"]
            append(
                out,
                name + " " + rival,
                interval(q["swapped"]["lag"]),
                show(q["swapped"]["m5"]["value"]),
                show(q["D"]["row1"]["value"]),
                show(q["D"]["all1"]["value"]),
                *[
                    show(q["interaction"][k])
                    for k in ("first", "restore", "interaction")
                ],
            )
    out += [
        "",
        *table(
            [
                "차단",
                "양쪽 1위 변화 일치",
                "추가",
                "교체 전 정답 손실",
                "새 정답",
                "96세트 내 최대 손실",
            ]
        ),
    ]
    for name, k in (
        ("62번만", "row1"),
        ("나머지", "rest"),
        ("모든 위치", "all1"),
        ("파일 복원", "reload"),
    ):
        append(
            out,
            name,
            *[
                sum(row["cuts"][k][v] for _, row in rows)
                for v in ("matched", "added", "lostLow", "gainedLow")
            ],
            max(row["damage"][k]["lostMax"] for _, row in rows),
        )
    return "\n".join(out) + "\n"


def main(root):
    doc = json.loads((root / "pivot-lagflow.json").read_bytes())
    (root / "PIVOT_LAGFLOW_TABLES.md").write_text(tabulate(doc))


if __name__ == "__main__":
    main(ROOT)
