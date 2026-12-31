"""Public aggregates for the complete switching experiment."""

import json

from experiments.cale import pivot_writebridge as p
from experiments.cale.pivot_lagflow_view import (
    WAYS,
    append,
    interval,
    show,
    table,
    titles,
)

SHORT = ("m1", "m2", "m3", "m5", "m7", "m11", "m15")
SIGNALS = ["62 값", "61 키·값", "62 키", "61 비율", "기타"]


def cells(d):
    return [
        (f"{i} · {bg.upper()} · {key}", m)
        for i, part in enumerate(d["parts"], 1)
        for bg, row in sorted(part.items())
        for key, m in sorted(row["metrics"].items())
    ]


def summary(d):
    views = cells(d)
    out = {}
    for k in p.MODES:
        m = []
        for field in ("forward", "reverse", "swapped"):
            z = [
                (v[field]["scores"] if field != "swapped" else v[field])[k]["value"]
                for _, v in views
            ]
            m.append([min(z), max(z)])
        out[k] = m
    return out


def choice_totals(d):
    rows = [row["choices"] for part in d["parts"] for row in part.values()]
    out = {}
    for k in p.MODES:
        out[k] = [
            sum(r["rows"][w][k][s][0] for r in rows)
            for w in WAYS
            for s in ("matched", "added", "ties")
        ]
        out[k] += [
            sum(r["mutual"][k][s][0] for r in rows) for s in ("matched", "added")
        ]
    return out


def tabulate(d):
    n, ind = d["changes"]
    out = titles(
        "writebridge",
        "61번에서 두 위치로 보내는 신호를 교차한 결과",
        f"단독 1위 변화 {n}건은 {ind}개 목록 집합에서 나왔다. 같은 입력을 두 방향에서 평가했다. 검정 단위는 전체 192개 목록 집합이다. F와 N은 58번이 각각 바뀐 배경과 유지된 배경이다.",
    )
    out.extend(
        [
            "## 모든 조합의 점수와 실제 선택",
            "",
            "숫자는 켠 경로의 합이다. 1은 62번 값, 2는 61번 키와 값, 4는 62번 키, 8은 61번의 감쇠와 쓰기율, 16은 나머지 경로다. k61·v61은 각각 62번 값에 61번 키 또는 값만 추가했다. early는 36층 입구의 62·63번, other는 37·39층의 61번, q62와 end는 36·38층의 61번에서 62번 질의와 63번 필터로 가는 경로다. no_는 그 조합의 여집합이다. rot은 회전, undo는 원상 복구다.",
            "",
            "R과 T는 여덟 조건에서의 범위다. 선택은 일치 / 추가 / 결과 동점 건수다. 양방향은 두 쪽 모두에서 일치 / 어느 한쪽이라도 추가된 건수다. 원래 두 단독 1위가 서로 다른 경우에만 일치를 센다.",
            "",
            *table(
                ["조합", "정방향 R", "역방향 R", "교환 T", "정방향", "역방향", "양방향"]
            ),
        ]
    )
    nums = choice_totals(d)

    def triple(z):
        return " / ".join(map(str, z))

    for k, z in summary(d).items():
        a = nums[k]
        append(
            out,
            k,
            *(f"{x:.3f}~{y:.3f}" for x, y in z),
            triple(a[:3]),
            triple(a[3:6]),
            triple(a[6:]),
        )
    views = cells(d)
    for w, label in WAYS.items():
        out.extend(
            [
                "",
                f"## {label} 점수와 구간",
                "",
                "각 셀은 R과 목록 단위 10,000회 재표집의 95% 구간이다. 통과는 절반 초과와 여집합 절반 미만, 여집합 대비 우세, 해당하는 경우 회전 대비 우세를 모두 요구한다.",
                "",
                *table(["조건", *SHORT, "통과"]),
            ]
        )
        for key, v in views:
            append(
                out,
                key,
                *(interval(v[w]["scores"][k]) for k in SHORT),
                ", ".join(v[w]["passed"]) or "없음",
            )
        out.extend(
            [
                "",
                f"### {label}의 평균 기여와 합산 예측",
                "",
                "다섯 경로를 여는 순서 120가지에 대해 R 증가량의 평균을 구했다. 마지막 세 열은 부분 점수만 더한 결과로 전체, 조합 3, 조합 7을 예측했다. 비교 기준은 모두 원래 양쪽 점수 차이의 제곱합으로 통일했다.",
                "",
                *table(["조건", *SIGNALS, "전체", "1+2", "3+4"]),
            ]
        )
        for key, v in views:
            append(
                out,
                key,
                *map(show, v[w]["order"]),
                *(
                    show(v[w]["additive"][k]["value"])
                    for k in ("singles", "m1+m2", "m3+m4")
                ),
            )
        out.extend(
            [
                "",
                f"### {label}에서 경로를 추가한 결과",
                "",
                "이전 조합으로 재현하지 못한 단독 1위 변화를 새로 재현한 수와, 그 반대로 잃은 수다. 검정 통과는 점수 오차 감소에 관한 결과다.",
                "",
                *table(
                    ["새 조합 − 이전 조합", "새 일치", "잃은 일치", "점수 통과 / 8"]
                ),
            ]
        )
        for label in sorted(views[0][1][w]["increments"]):
            counts = [
                sum(
                    row["choices"]["edits"][label][w][k][0]
                    for part in d["parts"]
                    for row in part.values()
                )
                for k in ("gained", "lost")
            ]
            append(
                out,
                label,
                *counts,
                sum(v[w]["increments"][label]["pass"] for _, v in views),
            )
    out.extend(
        [
            "",
            "## 양방향 대비의 복원율 T",
            "",
            "양방향을 함께 바꾼 뒤 원래의 점수 대비가 거꾸로 재현돼야 T가 1이 된다. 통과는 절반 초과를 검정했다.",
            "",
            *table(["조건", *SHORT, "통과"]),
        ]
    )
    for key, v in views:
        append(
            out,
            key,
            *(interval(v["swapped"][k]) for k in SHORT),
            ", ".join(k for k in SHORT if v["tests"][k]["pass"]) or "없음",
        )
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    doc = json.loads((p.ROOT / "pivot-writebridge.json").read_bytes())
    (p.ROOT / "PIVOT_WRITEBRIDGE_TABLES.md").write_text(tabulate(doc))
