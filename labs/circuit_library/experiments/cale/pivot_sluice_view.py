"""A public numeric appendix and a separate local reader with individual cases."""

import json
import math

from experiments.cale import full
from experiments.cale import pivot_sluice_report as r
from experiments.cale.causal_stats import check

p = r.p
FIELDS = (
    "won",
    "gained",
    "lost",
    "ties",
    "oneChange",
    "reverse",
    "exact",
    "shared",
    "new",
    "bothSame",
)
MEASURES = ("near", "far", "rival")


def validate(doc):
    check(
        doc["arms"] == list(p.ARMS)
        and len(doc["contexts"]) == 2
        and doc["results"] == r.agreement(doc["contexts"])
        and doc["results"]["tests"] == 1140,
        "design",
    )
    for c in doc["contexts"]:
        d = c["decisions"]
        check(
            set(d) == set(p.ARMS) and len(c["cases"]) == d["joint"]["reverse"],
            "complete",
        )
        for t in d.values():
            check(
                all(type(t[k]) is int and 0 <= t[k] <= 3072 for k in FIELDS), "counts"
            )
            check(
                t["won"] == d["native"]["won"] + t["gained"] - t["lost"]
                and t["shared"] + t["new"] == t["reverse"]
                and t["bothSame"] <= t["shared"] <= d["joint"]["reverse"],
                "ledger",
            )
        for ex in c["cases"]:
            w = ex["letters"]
            check(
                w.isascii()
                and w.isupper()
                and w.isalpha()
                and len(w) == 6
                and w[5 * ex["indices"][2]] == ex["target"],
                "case",
            )
            check(
                len(ex["winners"]) == len(ex["ties"]) == len(ex["leads"]) == len(p.ARMS)
                and all(
                    len(ids) == 2 and all(type(i) is int and i >= 0 for i in ids)
                    for ids in ex["winners"]
                ),
                "tokens",
            )
        for k in ["geometry", *MEASURES]:
            check(
                all(math.isfinite(x["value"]) for x in c[k]["values"].values()),
                "numeric",
            )


def line(*fields):
    return "| " + " | ".join(map(str, fields)) + " |"


def columns(*names):
    return [line(*names), line("---", *(["---:"] * (len(names) - 1)))]


def tables(doc):
    validate(doc)
    text = [
        "# 35층 60번의 신호와 실제 결정 집계",
        "",
        "[실험 판정](PIVOT_SLUICE.md) · [조건 정의](pivot_sluice.py) · [집계 코드](pivot_sluice_view.py)",
        "",
        "## 다섯 입력의 조합",
        "",
        (
            "Q와 G는 60번의 질의와 게이트, K와 V는 58번의 키와 값이다. E는 59·60번의 키와 값이다. "
            "선택한 입력은 두 줄바꿈을 교체한 실행에서, 나머지는 원본에서 가져왔다. "
            "마지막에는 60번 7번 헤드 출력만 옮겼다. 1은 완전 재현, 0은 원래 거리 유지다. "
            "판정은 조합과 나머지 조합을 비교한 모든 사전 기준을 통과한 경우에만 표시한다."
        ),
        "",
        *columns(
            "조합",
            "입력",
            "벡터 ①",
            "벡터 ②",
            "① 안쪽",
            "① 반대",
            "② 안쪽",
            "② 반대",
            "공통 통과",
        ),
    ]
    for i, k in enumerate(p.CUBE):
        src = "".join(t for j, t in enumerate("QGKVE") if i & (1 << j))
        cells = [c["geometry"] for c in doc["contexts"]] + [
            c[m] for c in doc["contexts"] for m in MEASURES[:2]
        ]
        flag = (
            "기준" if i in (0, 31) else ("통과" if k in doc["results"]["both"] else "–")
        )
        text.append(
            line(
                k,
                src or "없음",
                *(f"{c['values'][k]['value']:.4f}" for c in cells),
                flag,
            )
        )
    text.extend(
        [
            "",
            "## 전체 어휘 기준",
            "",
            (
                "정답·증가·감소·1위 동점은 문맥별 3,072개 입력에서 센다. 이후 열은 원래 한쪽만 단독 정답인 쌍에서 "
                "한쪽만 변화, 정오가 양방향 역전, 두 단독 1위가 서로 정확히 교환, 두 줄바꿈 교체와 공통인 역전, "
                "그때 없던 새 역전, 공통 역전 중 양쪽 단독 1위까지 같은 쌍이다. 행끼리 합산하지 않는다."
            ),
        ]
    )
    for j, c in enumerate(doc["contexts"], 1):
        text.extend(
            [
                "",
                f"### 문맥 {j}",
                "",
                *columns(
                    "조건",
                    "정답",
                    "증가",
                    "감소",
                    "동점",
                    "한쪽",
                    "역전",
                    "교환",
                    "공통",
                    "신규",
                    "1위 일치",
                ),
            ]
        )
        for k in p.ARMS:
            text.append(line(k, *(c["decisions"][k][s] for s in FIELDS)))
    return "\n".join(text) + "\n"


def compact(doc):
    validate(doc)
    groups = []
    for c in doc["contexts"]:
        item = {k: c[k] for k in ("eligible", "cases", "decisions")}
        item["vector"] = [c["geometry"]["values"][k]["value"] for k in p.CUBE]
        item["fraction"] = c["geometry"]["fraction"]
        item["cosine"] = c["geometry"]["cosine"]
        for m in MEASURES:
            z = c[m]
            item[m] = {
                key: {k: val["value"] for k, val in z[key].items()}
                for key in ("values", "errors", "weights")
            }
        groups.append(item)
    return {"groups": groups, "arms": list(p.ARMS), "flags": doc["results"]}


def render(doc):
    page = (p.ROOT / "pivot-sluice.html.in").read_text()
    check(page.count("__DATA__") == 1, "template")
    return page.replace(
        "__DATA__",
        json.dumps(compact(doc), allow_nan=False, separators=(",", ":")).replace(
            "<", "\\u003c"
        ),
    )


if __name__ == "__main__":
    doc = json.loads((p.ROOT / "pivot-sluice.json").read_bytes())
    full.atomic(p.ROOT / "PIVOT_SLUICE_TABLES.md", tables(doc))
    full.atomic(p.ROOT / "pivot-sluice.html", render(doc))
