"""Regenerate the public aggregates and the private, offline comparison."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def titles(name, title, slug):
    return [
        f"# {title}",
        "",
        f"[연구 판정](PIVOT_{name.upper()}.md) · [설계](pivot_{name}.py) · [집계](pivot_{name}_report.py) · [검산](../../tests/test_cale_pivot_{name}_report.py)",
        "",
        slug,
        "",
    ]


def lagrows(d):
    return [
        (i, bg, doc)
        for i, part in enumerate(d["parts"], 1)
        for bg, doc in part["backgrounds"].items()
    ]


def table(keys):
    fmt = lambda z: "| " + " | ".join(map(str, z)) + " |"
    return [fmt(keys), fmt(["---", *(["---:"] * (len(keys) - 1))])]


def append(out, *cells):
    out.append("| " + " | ".join(map(str, cells)) + " |")


def val(metric, kind, key):
    return metric["scores"][kind][key]["value"]


def show(x):
    return "—" if x is None else f"{x:.4f}"


def two(row, kind, key):
    return " / ".join(show(val(row["metrics"][m], kind, key)) for m in ("near", "far"))


def lags(d):
    out = titles(
        "lagtap",
        "한 칸 전 합성곱 계수와 두 위치의 쓰기",
        "각 행은 192세트에서 파생된 3,072회 실행이다. 두 숫자는 안쪽 / 반대 끝 경쟁자 순서다. D는 점수 변화의 제곱합 감소율, T는 원래 점수 변화 복원율이다. 1위 일치는 두 입력의 단독 1위가 모두 목표와 맞은 변화만 센다. 추가는 목표에서 변화가 없던 경우다. 가장 큰 손실은 원래 지시의 96세트 구간별 정답 손실 최댓값이다.",
    )
    out += [
        "## 62번 필터에서 서로 다른 원소 수",
        "",
        "각 행에서 6,144개 저·고 입력 쌍을 비교했다. 차단한 채널은 키와 값이다. 서로 다른 열의 개수는 각 입력에서 다른 원소를 센 뒤 합산했다.",
        "",
    ]
    out += table(
        ["층·배경·성분", "원본", "현재", "한 칸 전", "두 칸 전", "세 칸 전", "복원"]
    )
    for i in range(2):
        for j in range(2):
            for k in range(2):
                append(
                    out,
                    f"{36 + 2 * i} · {'NF'[j]} · {'KV'[k]}",
                    *(a[k] for a in d["sums"][i][j]),
                )
    for i, bg, row in lagrows(d):
        out += [
            "",
            f"## 문맥 {i} · {bg.upper()}",
            "",
            f"기준의 단독 1위 변화 {row['goal']['moves']}건, 정오 역전 {row['goal']['reverse']}쌍.",
            "",
            *table(
                [
                    "차단",
                    "D",
                    "T",
                    "1위 변화",
                    "일치",
                    "추가",
                    "역전 일치",
                    "동점 전 / 후",
                    "기존 정답 손실",
                    "가장 큰 손실",
                    "보존",
                ]
            ),
        ]
        for k, a in row["cuts"].items():
            s = row["damage"][k]
            append(
                out,
                k,
                two(row, "D", k),
                two(row, "T", k),
                a["moves"],
                a["matched"],
                a["added"],
                a["bothMatch"],
                f"{a['tiesLow']} / {a['ties']}",
                s["lost"],
                s["lostMax"],
                "통과" if s["intact"] else "미달",
            )
        out += [
            "",
            *table(
                [
                    "마스크",
                    "일반 R",
                    "누적 R",
                    "일반 일치",
                    "추가",
                    "역전 일치",
                    "추가 역전",
                    "누적 일치",
                    "추가",
                    "역전 일치",
                ]
            ),
        ]
        for k, a in row["routes"]["natural"].items():
            b = row["routes"]["history"][k]
            append(
                out,
                k,
                two(row, "natural", k),
                two(row, "history", k),
                a["matched"],
                a["added"],
                a["bothMatch"],
                a["new"],
                b["matched"],
                b["added"],
                b["bothMatch"],
            )
        out += [
            "",
            *table(
                [
                    "경쟁자",
                    "키 코사인",
                    "값 코사인",
                    "키 상대오차",
                    "값 상대오차",
                    "점수 검정 통과",
                ]
            ),
        ]
        for m, label in (("near", "안쪽"), ("far", "반대")):
            z = row["metrics"][m]
            append(
                out,
                label,
                *(
                    show(z["geometry"][k][f])
                    for f in ("cosine", "residual")
                    for k in ("1", "2")
                ),
                ", ".join(z["verdict"]) or "없음",
            )
    return "\n".join(out) + "\n"


def splitrows(d):
    return [(f"{z['task'].upper()} · {z['role']}", z) for z in d["rows"]]


def pair(z, k):
    def read(m):
        if k.startswith("m"):
            return m["scores"][k[1:]]["value"]
        if k.startswith("drop"):
            return m["scores"]["d" + k[4:]]["value"]
        return m["extended"][k]["value"]

    return [
        read(z["metrics"][k]) if k in z["metrics"] else None
        for k in ("A-ref", "A-gold")
    ]


def both(z, k):
    return " / ".join(map(show, pair(z, k)))


def readout(d):
    out = titles(
        "readsplit",
        "38층에서 마지막 위치와 앞부분을 따로 차단한 결과",
        "행마다 192문항이다. 두 점수는 A와 B·C·D 평균의 차이 / A와 정답의 차이 순서다. A가 정답일 때는 후자를 생략한다. 일치와 추가는 원래 맞던 문항이 A로 바뀐 경우만 센다. 숫자 0~3은 각각 헤드 0~7, 8~15, 16~23, 24~31이다.",
    )
    out += [
        "## 개입 전 정답과 A의 점수 차이",
        "",
        "구간은 4 이하, 4 초과 6 이하, 6 초과다. 분자는 A 오답, 분모는 기존 단독 정답 수다. 예측은 766번의 해당 행 평균을 사용했다.",
        "",
        *table(
            [
                "질문",
                "구간 1",
                "구간 2",
                "구간 3",
                "예측 성공",
                "거짓 양성",
                "누락",
                "A 공동 1위",
            ]
        ),
    ]
    for name, z in splitrows(d):
        if "risks" in z:
            q = z["risks"]
            append(
                out,
                name,
                *(f"{b}/{a}" for a, b, *_ in q["gapA"]),
                q["tp"],
                q["fp"],
                q["fn"],
                q["tieA"],
            )
    for name, z in splitrows(d):
        out += [
            "",
            f"## {name}",
            "",
            *table(["조합", "R", "정답", "A 손실", "일치", "추가", "동점", "통과"]),
        ]
        for k in (0, 1, 14, 15, 48, 49, 59, 61, 63):
            key = f"m{k}"
            x = z["choices"][key]
            append(
                out,
                k,
                both(z, key),
                x["won"],
                x["lostA"],
                x["matchedA"],
                x["addedA"],
                x["ties"],
                "기준" if k in (0, 63) else "통과" if k in z["passed"] else "미달",
            )
        out += [
            "",
            *table(
                [
                    "차단",
                    "D",
                    "원본 손실",
                    "개입 후 정답",
                    "A 손실",
                    "동점",
                    "원본 보존",
                    "필요성",
                ]
            ),
        ]
        for scope in ("drop", "last", "prefix"):
            for j in range(4):
                key = scope + str(j)
                t = z["lesions"][j] if scope == "drop" else z["sites"][key]
                passed = j in z["drops"] if scope == "drop" else key in z["leaders"]
                x = t["contrast"]
                append(
                    out,
                    key,
                    both(z, key),
                    z["choices"][key + ".0"]["lost"],
                    x["won"],
                    x["lostA"],
                    x["ties"],
                    "통과" if t["intact"] else "미달",
                    "통과" if passed else "미달",
                )
        out += [
            "",
            *table(
                [
                    "헤드",
                    "48에 추가 R",
                    "여집합 R",
                    "추가 시 A 손실",
                    "일치",
                    "추가",
                    "동점",
                    "점수 우세",
                ]
            ),
        ]
        for j in range(32):
            key = f"add{j}"
            x = z["choices"][key]
            append(
                out,
                j,
                both(z, key),
                both(z, f"omit{j}"),
                x["lostA"],
                x["matchedA"],
                x["addedA"],
                x["ties"],
                "통과" if key in z["leaders"] else "미달",
            )
    return "\n".join(out) + "\n"


def compact_lag(doc):
    panels = []
    for i, b, row in lagrows(doc):
        cuts = []
        for k, z in row["cuts"].items():
            damage = row["damage"][k]
            cuts.append(
                [
                    k,
                    *(
                        val(row["metrics"][m], tag, k)
                        for tag in ("D", "T")
                        for m in ("near", "far")
                    ),
                    z["matched"],
                    z["added"],
                    damage["lost"],
                    z["ties"],
                    damage["intact"],
                ]
            )
        panels.append([f"문맥 {i} · {b.upper()}", row["goal"]["moves"], cuts])
    return panels


def compact_heads(doc):
    panels = []
    for name, z in splitrows(doc):
        cuts = []
        for scope in ("drop", "last", "prefix"):
            for j in range(4):
                k = f"{scope}{j}"
                x = z["lesions"][j] if scope == "drop" else z["sites"][k]
                passed = j in z["drops"] if scope == "drop" else k in z["leaders"]
                cuts.append(
                    [
                        k,
                        *pair(z, k),
                        x["contrast"]["lostA"],
                        z["choices"][k + ".0"]["lost"],
                        x["intact"],
                        passed,
                    ]
                )
        for k in ("m14", "m48", "m49", "m63", *(f"add{j}" for j in range(32))):
            x = z["choices"][k]
            cuts.append(
                [
                    k,
                    *pair(z, k),
                    x["matchedA"],
                    x["addedA"],
                    x["lostA"],
                    k in z["leaders"]
                    or (k.startswith("m") and int(k[1:]) in z["passed"]),
                ]
            )
        panels.append([name, z["choices"]["m63"]["lostA"], cuts])
    return panels


def render(a, b, template):
    content = json.dumps(
        [compact_lag(a), compact_heads(b)],
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    if template.count("__RESULTS__") != 1 or "<" in content:
        raise ValueError("unsafe or missing insertion")
    return template.replace("__RESULTS__", content)


def main(root):
    a, b = [
        json.loads((root / f"pivot-{name}.json").read_bytes())
        for name in ("lagtap", "readsplit")
    ]
    for name, txt in (("LAGTAP", lags(a)), ("READSPLIT", readout(b))):
        (root / f"PIVOT_{name}_TABLES.md").write_text(txt)
    template = (root / "pivot-readsplit.html.in").read_text()
    (root / "pivot-readsplit.html").write_text(render(a, b, template))


if __name__ == "__main__":
    main(ROOT)
