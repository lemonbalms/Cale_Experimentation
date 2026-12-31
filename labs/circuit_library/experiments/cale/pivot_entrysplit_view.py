"""Regenerate the score, swap, recovery and choice summaries for study 806."""

import json

from experiments.cale import pivot_entrysplit_report as r
from experiments.cale.pivot_lagflow_view import append, interval, table, titles

p = r.p


def metrics(doc):
    return [
        (k + " · " + way, q)
        for k, row in sorted(doc["cells"].items())
        for way, q in sorted(row["metrics"].items())
    ]


def totals(doc, k):
    pairs = [c["choices"]["rows"][k] for c in doc["cells"].values()]
    return [
        sum(q[w][field][0] if field != "wins" else q[w][field] for q in pairs)
        for w in r.WAYS
        for field in ("matched", "added", "ties", "wins")
    ] + [sum(q[f][0] for q in pairs) for f in ("matched", "added")]


def span(doc, k):
    rows = metrics(doc)

    def ends(a):
        return [min(a), max(a)]

    return [
        ends(
            [(m[w]["scores"] if w != "swapped" else m[w])[k]["value"] for _, m in rows]
        )
        for w in (*r.WAYS, "swapped")
    ]


def counts(doc, k):
    tests = metrics(doc)
    return [sum(k in m[w]["passed"] for _, m in tests) for w in r.WAYS] + [
        sum(m["tests"][k]["pass"] for _, m in tests)
    ]


def increments(doc, key):
    changes = [c["choices"]["changes"][key] for c in doc["cells"].values()]
    return [
        sum(m[w]["increments"][key]["pass"] for _, m in metrics(doc)) for w in r.WAYS
    ] + [sum(z) for z in zip(*changes, strict=True)]


def tabulate(doc):
    out = titles(
        "entrysplit",
        "36층 입구의 두 위치를 따로 교환한 결과",
        f"단독 1위가 바뀐 {doc['changes'][0]}건은 목록 {doc['changes'][1]}세트에서 나왔다. 1은 한 칸 뒤의 값, 2는 61번 키·값, 4와 8은 36층 입구의 62번과 63번, 16은 나머지 경로다. 조합은 번호를 더한다. rot7·11·15에서는 입구 신호만 회전했다.",
    )
    out += [
        "## 점수와 선택",
        "",
        "각 방향은 일치 / 추가 / 동점 / 단독 정답 순이다. 정답은 6,144개 입력에 두 배경을 적용한 12,288회 중에서 센다. 양방향은 공통 일치 / 어느 쪽이든 추가다. 통과는 정방향 R / 역방향 R / 양방향 T의 조건 수다. 사전 검정에 포함하지 않은 조합은 빈칸으로 뒀다.",
        "",
        *table(
            [
                "개입",
                "정방향 R",
                "역방향 R",
                "T",
                "정방향",
                "역방향",
                "양방향",
                "통과 / 8",
            ]
        ),
    ]

    def fmt(z):
        return " / ".join(map(str, z))

    for k in p.MODES:
        z = totals(doc, k)
        append(
            out,
            k,
            *(f"{a:.3f}~{b:.3f}" for a, b in span(doc, k)),
            fmt(z[:4]),
            fmt(z[4:8]),
            fmt(z[8:]),
            fmt(counts(doc, k)) if k in r.FOCUS else "",
        )
    out += [
        "",
        "## 기여와 손실",
        "",
        "첫 두 열은 각 방향에서 점수 오차가 줄었다는 검정을 통과한 수다. 뒤 네 열은 두 방향에서 같은 1위 변화를 재현하거나 어느 한쪽에서 새 1위 변화를 만든 건수의 변동이다.",
        "",
        *table(
            [
                "조합 차이",
                "정방향 / 8",
                "역방향 / 8",
                "공통 획득",
                "공통 손실",
                "추가 발생",
                "추가 해소",
            ]
        ),
    ]
    for i, j in r.EDITS:
        key = i + "-" + j
        append(out, key, *increments(doc, key))
    out += [
        "",
        "## 선택 비교",
        "",
        "목록별로 양방향 공통 일치 수에서 추가 변화 수를 뺀 값을 비교했다. 각 열은 양의 세트 수 / 음의 세트 수 / 단측 p다. 동률은 부호검정에서 제외했다.",
        "",
        *table(["비교", *sorted(doc["cells"]), "통과 / 4"]),
    ]
    for i, j in r.COMPARE:
        key = i + "-" + j
        z = [q["choices"]["tests"][key] for _, q in sorted(doc["cells"].items())]
        append(
            out,
            key,
            *(f"{t['positive']} / {t['negative']} / {t['p']:.4g}" for t in z),
            sum(t["pass"] for t in z),
        )
    for w, title in zip(
        (*r.WAYS, "swapped"), ("정방향 R", "역방향 R", "양방향 T"), strict=True
    ):
        out += [
            "",
            f"## {title}와 95% 구간",
            "",
            "첫 숫자는 문맥이다. n은 58번 그대로, f는 58번도 교환했다. near는 안쪽 글자, far는 반대편 끝 글자다.",
            "",
            *table(["조건", *r.FOCUS]),
        ]
        for lab, m in metrics(doc):
            a = m[w]["scores"] if w in r.WAYS else m[w]
            append(out, lab, *(interval(a[k]) for k in r.FOCUS))
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    data = json.loads((p.ROOT / "pivot-entrysplit.json").read_bytes())
    (p.ROOT / "PIVOT_ENTRYSPLIT_TABLES.md").write_text(tabulate(data))
