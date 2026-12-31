"""Aggregate-only tables and a standalone reader for the 16 position subsets."""

import json

from experiments.cale import full
from experiments.cale import pivot_relays as p
from experiments.cale.causal_stats import check
from experiments.cale.pivot_initials_view import decimal, hdr, label, line, test


def subset(k):
    if not k:
        return "원본"
    return " + ".join(
        "·".join(map(str, group)) for i, group in enumerate(p.GROUPS) if k & (1 << i)
    )


def tables(doc):
    cells = doc["cells"]
    out = [
        "# 역할 토큰과 주변 위치의 개입 결과",
        "",
        "[연구 판정](PIVOT_RELAYS.md) · [설계](pivot_relays.py) · [검산](../../tests/test_cale_pivot_relays_audit.py)",
        "",
        "u는 uppercase에서 capital로, c는 반대로 바꾼다. 각 조건은 192세트의 768쌍이다. 단독 1위만 정답으로 센다. 조건 번호 1과 2는 서로 다른 지시 문맥이다.",
        "",
        "## 기준과 실제 단어 교체",
        "",
        *hdr(
            "조건",
            "원본 기준",
            "정답 u",
            "정답 c",
            "U u",
            "U c",
            "획득",
            "손실",
            "1위 변경",
        ),
    ]
    for i, c in enumerate(cells):
        a = c["sides"][0]["choices"]
        b, d = a["native"], a["donor"]
        out.append(
            line(
                label(i),
                test(c["eligible"]),
                b["won"],
                d["won"],
                b["U"][0],
                d["U"][0],
                d["gained"],
                d["lost"],
                d["goalChanges"],
            )
        )
    out.extend(
        [
            "",
            "## 양방향 검정",
            "",
            "역할 쌍은 단어 교체 전체가 목표다. 한 위치 우세는 각각 두 위치 교체와 여섯 위치 교체를 목표로 삼았다. 위치 판정은 U−C와 정답−U 모두 통과해야 한다. 선택성은 정답−U가 절반을 넘고 정답−안쪽이 절반 미만일 때 통과한다.",
            "",
            *hdr("조건", "역할 쌍", "선택성", "쌍 59", "쌍 60", "여섯 59", "여섯 60"),
        ]
    )
    for i, c in enumerate(cells):
        out.append(
            line(
                label(i),
                *[
                    test(c["pass"][k])
                    for k in (
                        "joint",
                        "selective",
                        "joint.m1",
                        "joint.m2",
                        "tail.m1",
                        "tail.m2",
                    )
                ],
            )
        )
    out.extend(
        [
            "",
            "## 두 역할 위치만 바꾼 효과",
            "",
            "단어를 실제로 바꾼 상태까지의 거리로 복원 지수를 구했다. 대괄호는 세트별 재표집 95% 구간이다. 일치는 단어를 바꿔 단독 1위가 달라진 건 중 같은 답으로 바뀐 수다. 추가 변화는 이 집합 밖에서 생긴 단독 1위 변화다.",
            "",
            *hdr(
                "조건",
                "출발",
                "U−C",
                "정답−U",
                "정답−안쪽",
                "정답",
                "일치",
                "추가 변화",
            ),
        ]
    )
    for i, c in enumerate(cells):
        for s, side in enumerate(c["sides"]):
            scores = [
                side["metrics"][gap]["word"]["values"]["m3"]
                for gap in ("U-C", "gold-U", "gold-near")
            ]
            a = side["choices"]["m3"]
            out.append(
                line(
                    label(i),
                    "uc"[s],
                    *[
                        decimal(z["value"])
                        + " ["
                        + ", ".join(map(decimal, z["interval"]))
                        + "]"
                        for z in scores
                    ],
                    a["won"],
                    a["matched"],
                    a["new"],
                )
            )
    out.extend(
        [
            "",
            "## ② sequence 첫 글자의 모든 조합",
            "",
            "다음 표의 목표는 단어 교체 전체다. U는 목록 밖 응답 수다. 동점은 오답으로 집계한다.",
            "",
            *hdr(
                "출발",
                "교체 위치",
                "U−C",
                "정답−U",
                "정답−안쪽",
                "정답",
                "U",
                "동점",
                "일치",
                "추가 변화",
            ),
        ]
    )
    for s, side in enumerate(cells[6]["sides"]):
        for k in range(16):
            key = p.ARMS[k]
            a = side["choices"][key]
            out.append(
                line(
                    "uc"[s],
                    subset(k),
                    *[
                        decimal(side["metrics"][gap]["word"]["values"][key]["value"])
                        for gap in ("U-C", "gold-U", "gold-near")
                    ],
                    a["won"],
                    a["U"][0],
                    a["ties"],
                    a["matched"],
                    a["new"],
                )
            )
    out.extend(
        [
            "",
            "## 평균 방향의 재사용",
            "",
            "두 기증 조건은 ① list 끝과 ② sequence 첫이다. 기증 조건마다 738번의 같은 32세트에서 두 배치씩 64쌍을 고정했다. 아래 목표는 59·60번을 직접 교체한 효과다. 평균과 투영의 통과는 두 지표를 양방향에서 모두 비교한 결과다. 투영에는 문항별 상대 입력이 필요하다.",
            "",
            *hdr(
                "조건",
                "기증",
                "평균",
                "투영",
                "평균 U−C u/c",
                "평균 정답−U u/c",
                "투영 U−C u/c",
                "나머지 U−C u/c",
            ),
        ]
    )
    for i, c in enumerate(cells):
        for j, k in enumerate(("far", "same")):

            def values(name, gap, cell=c, bank=k):
                return " / ".join(
                    decimal(
                        s["metrics"][gap]["joint"]["values"][bank + "." + name]["value"]
                    )
                    for s in cell["sides"]
                )

            out.append(
                line(
                    label(i),
                    j + 1,
                    test(c["pass"]["joint." + k + ".mean"]),
                    test(c["pass"]["joint." + k + ".axis"]),
                    values("mean", "U-C"),
                    values("mean", "gold-U"),
                    values("axis", "U-C"),
                    values("rest", "U-C"),
                )
            )
    return "\n".join(out) + "\n"


def view(root, doc):
    check(doc["tests"] == 3888 and len(doc["cells"]) == 8, "coverage")
    keys = ("native", *p.SITES, *p.FIXED, "~m3", "donor")
    data = []
    for c in doc["cells"]:
        for s in c["sides"]:
            scores = {}
            for g, m in s["metrics"].items():
                scores[g] = {
                    k: {
                        "r": [v["values"][q] for q in keys],
                        "phi": v["phi"],
                        "ij": v["interaction"],
                    }
                    for k, v in m.items()
                }
            choices = [
                [
                    a["won"],
                    a["U"][0],
                    a["ties"],
                    a["matched"],
                    a["new"],
                    a["goalChanges"],
                ]
                for a in (s["choices"][q] for q in keys)
            ]
            data.append(
                {
                    "scores": scores,
                    "choices": choices,
                    "eligible": c["eligible"],
                    "pass": c["pass"],
                }
            )
    raw = json.dumps(
        {"data": data, "names": [subset(i) for i in range(16)]},
        allow_nan=False,
        separators=(",", ":"),
    )
    page = (root / "pivot-relays.html.in").read_text()
    check(page.count("@@DATA@@") == 1 and "<" not in raw, "safe data")
    return page.replace("@@DATA@@", raw)


if __name__ == "__main__":
    root = p.ROOT
    doc = json.loads((root / "pivot-relays.json").read_bytes())
    check(doc["spec"] == p.spec(), "inputs")
    full.atomic(root / "PIVOT_RELAYS_TABLES.md", tables(doc))
    full.atomic(root / "pivot-relays.html", view(root, doc))
