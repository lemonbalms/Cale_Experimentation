"""Publish aggregate tables. Render an offline explorer without per-item data."""

import json

from experiments.cale import pivot_arrival_report as r
from experiments.cale.causal_stats import check
from experiments.cale.pivot_lagflow_view import append, interval, table, titles

p = r.p
LABELS = {
    "m0": "출발 그대로",
    "m31": "전체 교환",
    "m3": "직접 두 경로",
    "m7": "직접 + 62번",
    "m11": "직접 + 63번",
    "m23": "63번만 제외",
    "m27": "62번만 제외",
    "carry": "35층에서 63번만 교환 후 재계산",
    "prefix": "35층에서 61·62번만 교환 후 재계산",
    "rot11": "직접 + 63번 변화 회전",
    "undo": "교환 후 복원",
}
TAGS = ("34 주의", "34 MLP", "35 주의", "35 MLP")
ORDER = (
    "m3",
    "m7",
    "m11",
    "rot11",
    "carry",
    "prefix",
    "m23",
    "m27",
    *p.PARTS,
    "m31",
    "m0",
    "undo",
)
FIELDS = (
    "move",
    "hit",
    "extra",
    "missTie",
    "missStrict",
    "extraTie",
    "extraStable",
    "mismatch",
)


def label(k):
    if k in p.PARTS:
        return (
            " + ".join(name for i, name in enumerate(TAGS) if p.PARTS[k] & (1 << i))
            or "추가 없음"
        )
    return LABELS[k]


def metrics(d):
    return {
        k + " " + rival: z[rival]
        for k, z in sorted(d["cells"].items())
        for rival in ("near", "far")
    }


def totals(d, k, cell=None):
    items = [d["cells"][cell]] if cell else list(d["cells"].values())
    rows = [q["choice"]["rows"][k] for q in items]
    return [sum(z[f] for z in rows) for f in FIELDS]


def verdict(z):
    return "통과" if z["pass"] else "미통과" if z["supported"] else "표본 부족"


def edge(d, k):
    axes = list(metrics(d).values())
    return [sum(a[w]["lead"][k]["pass"] for a in axes) for w in r.WAYS] + [
        sum(q["choice"]["tests"][k]["pass"] for q in d["cells"].values())
    ]


def span(d, k, w):
    v = [row[w]["scores"][k]["value"] for row in metrics(d).values()]
    return f"{min(v):.3f}~{max(v):.3f}"


def tabulate(d):
    g, n = d["moves"]
    out = titles(
        "arrival",
        "34·35층이 마지막 위치에 전달한 정보",
        f"768세트에서 파생한 49,152쌍 중 단독 1위 변화는 {g}건이고 {n}세트에 분포한다. 어텐션은 ‘주의’로 줄였다. w는 직접 두 경로를 교환한 뒤 네 출력 중 지정한 항만 추가한다. carry·prefix도 같은 두 직접 경로를 쓴다.",
    )
    out += [
        "## 양방향 일치와 오류",
        "",
        "공통은 양방향에서 모두 상대의 단독 1위를 재현한 변화다. 누락은 한 방향 이상 동점인 경우와 모두 단독 1위인 경우로 나눴다. 추가는 한쪽 이상 원래 동점인 경우와 양쪽 1위가 같았던 경우로 나눴다. 전체 불일치는 동점 상태까지 포함해 한 방향이라도 목표와 다른 수다.",
        "",
        *table(
            [
                "개입",
                "교환 항목",
                "공통",
                "누락 동점",
                "누락 단독",
                "추가 계",
                "추가 동점",
                "추가 동일",
                "전체 불일치",
            ]
        ),
    ]
    for k in ORDER:
        _, hits, extra, ties, other, edge_tie, stable, diff = totals(d, k)
        append(out, k, label(k), hits, ties, other, extra, edge_tie, stable, diff)
    out += [
        "",
        "## 점수 회복과 원래 정답 손실",
        "",
        "범위는 8개 조건의 최솟값과 최댓값이다. 각 방향의 수는 단독 정답 / 동점 / 출발 정답 손실 / 출발 오답·동점에서 회복 / 도착 정답 손실 / 도착 오답·동점에서 회복 순이다.",
        "",
        *table(["개입", "정방향 R", "역방향 R", "T", "정방향", "역방향"]),
    ]
    for k in ORDER:
        row = []
        for way in r.WAYS:
            q = [z["choice"]["rows"][k][way] for z in d["cells"].values()]
            row.append(
                " / ".join(
                    str(sum(v[f] for v in q))
                    for f in (
                        "wins",
                        "ties",
                        "lostStart",
                        "gainedStart",
                        "lostTarget",
                        "gainedTarget",
                    )
                )
            )
        append(out, k, *(span(d, k, w) for w in r.AXES), *row)
    out += [
        "",
        "## 사전 비교",
        "",
        "앞 조건이 뒤 조건보다 좋은지 검정했다. 점수는 방향별 오차 우세, 선택은 공통에서 추가를 뺀 수의 우세다. ±는 통합 선택에서 개선·악화된 목록 수다. 구간은 목록당 평균 변화의 층화 재표집 95% 구간이다. 통합 검정은 절반 두 개와 네 묶음의 방향도 요구한다. 기준 입력의 적격 여부는 별도로 적용한다.",
        "",
        *table(
            [
                "조건",
                "정 / 8",
                "역 / 8",
                "선택 / 4",
                "통합 차이",
                "목록 ±",
                "단측 p",
                "구간",
                "통합",
            ]
        ),
    ]
    for k in r.EDGES:
        z = d["choice"][k]
        append(
            out,
            k,
            *edge(d, k),
            z["difference"],
            f"{z['positive']} / {z['negative']}",
            f"{z['p']:.5g}",
            " ~ ".join(f"{f:.5f}" for f in z["interval"]),
            verdict(z),
        )
    out += [
        "",
        "## 조건별 선택 비교",
        "",
        "각 셀은 개선 목록 / 악화 목록 / 단측 p 순이다. 문맥 번호 뒤의 n은 58번 그대로, f는 58번도 교환한 경우다.",
        "",
        *table(["조건", *sorted(d["cells"])]),
    ]
    for k in r.EDGES:
        tests = [z["choice"]["tests"][k] for _, z in sorted(d["cells"].items())]
        append(
            out,
            k,
            *(f"{z['positive']} / {z['negative']} / {z['p']:.4g}" for z in tests),
        )
    out += [
        "",
        "## 순서를 바꾸어 측정한 네 출력의 평균 기여",
        "",
        "16개 조합에서 각 항을 추가하는 24개 순서의 평균 변화다. 합은 w15에서 w0을 뺀 값과 같다. 별도 가설 검정은 적용하지 않았다.",
        "",
        *table(["조건", "측정", *TAGS, "합"]),
    ]
    for k, m in metrics(d).items():
        for w in r.AXES:
            parts = m[w]["marginal"]
            append(out, k, w, *(f"{v:.5f}" for v in (*parts, sum(parts))))
    for w, title in zip(r.AXES, ("정방향 R", "역방향 R", "양방향 T"), strict=True):
        for rival in ("near", "far"):
            out += [
                "",
                f"## {title}와 95% 구간 · {rival}",
                "",
                "near는 안쪽, far는 반대 끝 경쟁자다. 절반 초과는 조건별 보정 검정을 통과한 수다.",
                "",
                *table(["개입", *sorted(d["cells"]), "절반 초과 / 4"]),
            ]
            for k in ORDER:
                v = [z[rival][w] for _, z in sorted(d["cells"].items())]
                append(
                    out,
                    k,
                    *(interval(a["scores"][k]) for a in v),
                    sum(a["over"][k]["pass"] for a in v) if k in r.TESTED else "—",
                )
    return "\n".join(out) + "\n"


def pack(d):
    check(set(ORDER) == set(p.MODES) and d["testCount"] == 1182, "coverage")
    return {
        "conditions": {
            k: {
                "name": label(k),
                "all": totals(d, k),
                **{
                    c: {
                        "counts": totals(d, k, c),
                        "scores": {
                            key: [v[key][w]["scores"][k] for w in r.AXES]
                            for key in ("near", "far")
                        },
                    }
                    for c, v in sorted(d["cells"].items())
                },
            }
            for k in ORDER
        },
        "comparisons": {
            k: [
                *edge(d, k),
                q["difference"],
                q["positive"],
                q["negative"],
                verdict(q),
                q["p"],
            ]
            for k, q in d["choice"].items()
        },
        "eligible": d["eligible"],
        "moves": d["moves"],
    }


def render(d):
    source = (p.ROOT / "pivot-arrival-compare.html.in").read_text()
    check(source.count("__SUMMARY__") == 1, "template")
    payload = json.dumps(
        pack(d), ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return source.replace("__SUMMARY__", payload.replace("<", "\\u003c"))


if __name__ == "__main__":
    doc = json.loads((p.ROOT / "pivot-arrival.json").read_bytes())
    (p.ROOT / "PIVOT_ARRIVAL_TABLES.md").write_text(tabulate(doc))
    (p.ROOT / "pivot-arrival-compare.html").write_text(render(doc))
