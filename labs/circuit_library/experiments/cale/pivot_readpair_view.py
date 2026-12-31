"""Publish aggregate counts, comparisons and a standalone readout explorer."""

import json
from pathlib import Path

from experiments.cale.pivot_readsplit_view import append, show, table, titles

ROOT = Path(__file__).resolve().parent
PAIRS = tuple(f"p{k}" for k in range(0, 32, 2))
KEYS = (*PAIRS, "h2", "h3", "group")


def primary(doc, lang):
    i = 5 if lang == "en" else 0
    return doc["rows"][i : i + 3]


def cases(rows, k):
    vals = [t["choices"][k] for t in rows]
    return [
        sum(v[x] for v in vals)
        for x in ("won", "lost", "lostA", "matchedA", "addedA", "ties")
    ]


def label(k):
    if k.startswith("p"):
        return f"{k[1:]}–{int(k[1:]) + 1}"
    return {"h2": "2", "h3": "3", "group": "0–7", "swap": "2·3 교환"}[k]


def one(m, k):
    return m["scores"][k]["value"]


def ci(m, k):
    z = m["scores"][k]
    return show(z["value"]) + " [" + ", ".join(show(x) for x in z["interval"]) + "]"


def tabulate(doc):
    out = titles(
        "readpair",
        "38층 헤드 쌍과 초기 점수 차이",
        "각 행은 독립 집합 192개에서 파생했다. A 오답은 원래 맞던 문항이 A 단독 1위로 변한 경우다. 동점은 전체 문항에서 센다. R은 전체 개입의 점수 변화 복원율, D는 차단 후 점수 변화의 제곱합 감소율이다. 두 지표에 표시한 구간은 두 묶음 안에서 10,000회 재표집한 95% 구간이다.",
    )
    out += [
        "## 원래 출력과 개입 결과",
        "",
        *table(
            [
                "지시문·형태",
                "원래 정답",
                "개입 정답",
                "개입 동점",
                "A 오답",
                "48 + 2·3 일치 / 추가",
                "48 + 0–7 일치 / 추가",
                "2·3 차단 후 A 오답",
                "차단만 한 정답 손실",
            ]
        ),
    ]
    for t in doc["rows"]:

        def hit(k, t=t):
            a = t["choices"][f"only.{k}.1"]
            return f"{a['matchedA']} / {a['addedA']}"

        v = t["choices"]
        append(
            out,
            t["task"] + " " + t["role"],
            v["native"]["won"],
            v["m63"]["won"],
            v["m63"]["ties"],
            v["m63"]["lostA"],
            hit("p2"),
            hit("group"),
            v["drop.p2.1"]["lostA"],
            v["drop.p2.0"]["lost"],
        )
    out += [
        "",
        "## 각 조건의 두 점수 지표",
        "",
        "참조는 A와 B·C·D 평균의 차이, 정답은 A와 정답의 차이다. 참조 지표는 계산 시 3배로 두었다. 순위는 16개 쌍 중 점추정값의 순서이며 검정 결과와 다를 수 있다. 상호작용은 48에 더한 두 헤드의 결합 효과에서 두 단독 효과를 뺀 평균이다.",
        "",
        *table(
            [
                "조건",
                "48 R",
                "48 + 2·3 R",
                "여집합 R",
                "순위",
                "2·3 D",
                "순위",
                "49 R",
                "상호작용",
                "쌍 / 차단 / 49 통과",
            ]
        ),
    ]
    for t in doc["rows"]:
        for metric, m in t["metrics"].items():
            append(
                out,
                t["task"]
                + " "
                + t["role"]
                + " "
                + ("참조" if metric == "A-ref" else "정답"),
                show(one(m, "m48")),
                ci(m, "only.p2.1"),
                show(one(m, "rest.p2.0")),
                m["rank"],
                ci(m, "p2"),
                m["dropRank"],
                show(one(m, "only.group.1")),
                show(m["interaction"]),
                " / ".join(
                    "예" if m["passed"][x] else "아니요"
                    for x in ("p2", "drop", "group")
                ),
            )
    for lang in ("ko", "en"):
        rows = primary(doc, lang)
        out += [
            "",
            f"## {lang} · A 없는 세 형태",
            "",
            "범위는 여섯 지표의 최솟값과 최댓값이다. 합은 576개 문항 기준이다. 각 헤드 쌍의 교체는 48에 더하고, 제외는 전체 개입에서 뺐다. 차단은 투영 가중치의 해당 열을 0으로 만들었다. 교환은 두 열 묶음의 순서를 뒤집었다.",
            "",
            *table(
                [
                    "헤드",
                    "열 제곱합",
                    "교체 R",
                    "차단 D",
                    "교체 일치 / 추가",
                    "제외 일치 / 추가",
                    "차단 또는 교환 일치 / 추가",
                    "원래 정답 손실",
                ]
            ),
        ]
        for k in (*KEYS, "swap"):

            def span(x, rows=rows):
                z = [one(m, x) for t in rows for m in t["metrics"].values()]
                return show(min(z)) + " ~ " + show(max(z))

            def rep(key, rows=rows):
                z = cases(rows, key)
                return f"{z[3]} / {z[4]}"

            swap = k == "swap"
            idx = {"h2": [2], "h3": [3], "group": range(8), "swap": [2, 3]}.get(k)
            if idx is None:
                idx = range(int(k[1:]), int(k[1:]) + 2)
            en = sum(doc["energy"][i] for i in idx)
            append(
                out,
                label(k),
                show(en),
                "—" if swap else span(f"only.{k}.1"),
                span(k),
                "—" if swap else rep(f"only.{k}.1"),
                "—" if swap else rep(f"rest.{k}.1"),
                rep(f"drop.{k}.1"),
                cases(rows, f"drop.{k}.0")[1],
            )
    mg = doc["margin"]
    out += [
        "",
        "## 자연 점수 차이의 겹침",
        "",
        "같은 목록·형태에서 양쪽 모두 원래 맞힌 문항을 대상으로 했다. 근접은 차이의 차가 0.125 이하, 낮음은 근접하면서 양쪽 차이가 모두 4 이하인 경우다. 오른쪽은 같은 묶음과 형태 안에서 목록을 바꿔도 허용한 일대일 대응이다.",
        "",
        *table(
            [
                "96세트 묶음",
                "공통 정답",
                "정확히 동일",
                "근접",
                "근접 A 오답 한 / 영",
                "낮음 세트",
                "낮음 문항",
                "목록 간 대응",
                "대응 A 오답 한 / 영",
                "대응 중 낮음",
            ]
        ),
    ]
    for j, b in enumerate(mg["natural"]["blocks"], 1):
        append(
            out,
            j,
            b["all"]["items"],
            b["exact"]["items"],
            b["close"]["items"],
            " / ".join(map(str, b["close"]["loss"])),
            b["low"]["sets"],
            b["low"]["items"],
            b["sorted"][0],
            " / ".join(map(str, b["sorted"][1:3])),
            b["sorted"][3],
        )
    out += [
        "",
        "## 출력 단계의 가상 보정",
        "",
        "한 문항에 정한 보정량은 모든 조건에서 같다. 단독 1위와 공동 1위를 구분한다. 수치는 한국어 / 영어 순서다.",
        "",
        *table(
            [
                "목표 차이",
                "전체 개입 A",
                "동점",
                "A 세트",
                "48",
                "48 + 2·3",
                "48 + 0–7",
                "2·3 차단",
                "0–7 차단",
            ]
        ),
    ]
    for g, row in mg["calibration"].items():

        def show_pair(k, m="wins", row=row):
            return " / ".join(map(str, row[k][m]))

        append(
            out,
            g,
            show_pair("m63"),
            show_pair("m63", "ties"),
            show_pair("m63", "sets"),
            *[
                show_pair(k)
                for k in (
                    "m48",
                    "only.p2.1",
                    "only.group.1",
                    "drop.p2.1",
                    "drop.group.1",
                )
            ],
        )
    return "\n".join(out) + "\n"


def compact(doc):
    data = []
    for lang in ("ko", "en"):
        rows = primary(doc, lang)
        data.append(
            [
                cases(rows, "m63")[2],
                [
                    [
                        label(k),
                        cases(rows, f"only.{k}.1")[3:5],
                        cases(rows, f"drop.{k}.1")[3:5],
                        cases(rows, f"drop.{k}.0")[1],
                        [
                            [one(m, f"only.{k}.1"), one(m, k)]
                            for t in rows
                            for m in [t["metrics"]["A-ref"], t["metrics"]["A-gold"]]
                        ],
                    ]
                    for k in KEYS
                ],
            ]
        )
    mg = doc["margin"]
    n = sum(b["all"]["items"] for b in mg["natural"]["blocks"])
    return {
        "heads": data,
        "common": n,
        "gaps": [
            [
                int(g),
                *[
                    row[x]["wins"]
                    for x in (
                        "m63",
                        "m48",
                        "only.p2.1",
                        "only.group.1",
                        "drop.p2.1",
                        "drop.group.1",
                    )
                ],
            ]
            for g, row in sorted(mg["calibration"].items())
        ],
    }


def render(doc, tpl):
    content = json.dumps(
        compact(doc), allow_nan=False, ensure_ascii=False, separators=(",", ":")
    )
    if "<" in content or tpl.count("__RESULTS__") != 1:
        raise ValueError("insertion")
    return tpl.replace("__RESULTS__", content)


def main(root):
    data = json.loads((root / "pivot-readpair.json").read_bytes())
    (root / "PIVOT_READPAIR_TABLES.md").write_text(tabulate(data))
    (root / "pivot-readpair.html").write_text(
        render(data, (root / "pivot-readpair.html.in").read_text())
    )


if __name__ == "__main__":
    main(ROOT)
