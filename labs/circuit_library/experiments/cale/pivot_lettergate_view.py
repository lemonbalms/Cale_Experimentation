"""Generate a local, offline comparison and public aggregate tables from the same records."""

import json
from pathlib import Path

from experiments.cale import full
from experiments.cale import pivot_scanwrites as scan
from experiments.cale.causal_stats import check
from experiments.cale.pivot_initials_view import hdr, line

ROOT = Path(__file__).resolve().parent
TAGS = ("alphashift", "scanwrites", "lettergate")
NAMES = (
    "기본",
    "평균",
    "59번",
    "60번",
    "반전",
    "회전",
    "위치 교환",
    "60 확대",
    "60 반전",
    "60 회전",
)
ROLES = ("A·U 없음", "U 정답", "U 반대 끝", "A 정답", "A 반대 끝")


def wire(doc):
    return (
        json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )


def fmt(v):
    if v is None:
        return "–"
    return f"{v:.4f}"


def token(i):
    return ("한국어" if i < 5 else "영어") + " · " + ROLES[i % 5]


def make_head(tag, title):
    return [
        f"# {title}",
        "",
        f"[연구 판정](PIVOT_{tag.upper()}.md) · [사전 설계](pivot_{tag}.py) · [집계](pivot_{tag}_report.py) · [독립 검산](../../tests/test_cale_pivot_{tag}_report.py)",
        "",
    ]


def languages(d, gate):
    name = TAGS[2 if gate else 0]
    arms = (
        [f"m{k}" for k in range(64)]
        if gate
        else [
            "native",
            "mean",
            "only59",
            "only60",
            "negative",
            "rotation",
            "swap",
            "scaled60",
            "minus60",
            "orth60",
            *(f"{s}{i}" for i in range(35, 40) for s in ("last", "prefix")),
        ]
    )
    out = make_head(
        name, "38층의 헤드 그룹과 출력 가중치" if gate else "A 손실과 마지막 위치 교체"
    )
    out.extend(
        [
            "한 행은 192문항이다. 손실은 원본에서 단독 정답이었던 문항이 단독 정답을 잃은 수다. A 손실은 이 중 A가 단독 1위가 된 수다. 일치는 60번만 바꿨을 때의 A 손실을 그대로 재현한 수다. A 기준은 A−평균(B,C,D)이다. A 정답 행의 A−정답은 계산하지 않았다.",
            "",
            "마스크의 1·2·4·8은 38층에서 0~7·8~15·16~23·24~31번 헤드가 앞부분의 변화를 읽도록 한다. 16은 38층에 들어오는 마지막 위치, 32는 39층에 들어오는 앞부분을 바꾼다. 제거율 D는 해당 열을 0으로 바꾼 뒤 두 입력 사이에 남은 점수 차이의 제곱합을 원래 값과 비교한 감소 비율이다."
            if gate
            else "마지막과 앞부분은 표시된 층 입구의 63번과 0~62번이다. 변화는 원본 대비 로짓 변화다. R은 60번만 바꾼 결과까지의 제곱오차 감소 비율이다.",
        ]
    )
    dest = []
    for i, z in enumerate(d["rows"]):
        a = z["accuracy"]
        out += [
            "",
            "## " + token(i),
            "",
            "원본 성적 기준 "
            + ("통과" if a["pass"] else "미달")
            + f". 두 묶음의 정답 수는 {a['byBlock'][0]}개와 {a['byBlock'][1]}개다.",
            "",
            *hdr(
                "조건",
                "정답",
                "획득",
                "손실",
                "동점",
                "A 손실",
                "일치",
                "A 기준 변화",
                "A−정답 변화",
                "A 기준 R",
                "A−정답 R",
            ),
        ]
        records = []
        for j, k in enumerate(arms):
            c = z["choices"][k]
            label = (
                str(j)
                if gate
                else NAMES[j]
                if j < 10
                else ("마지막 " if j % 2 == 0 else "앞부분 ") + k[-2:]
            )
            means = []
            values = []
            for key, scale in (("A-ref", 3), ("A-gold", 1)):
                m = z["metrics"].get(key)
                if m is None:
                    means.append(None)
                    values.append(None)
                else:
                    v = m["means"]
                    means.append(
                        ((v[j + 1] - v[0]) if gate else (v[k] - v["native"])) / scale
                    )
                    values.append(
                        (m["scores"][str(j)] if gate else m["routes"]["scores"][k])[
                            "value"
                        ]
                    )
            nums = [
                c[b]
                for b in (
                    "won",
                    "gained",
                    "lost",
                    "ties",
                    "lostA",
                    "matchedA" if gate else "matched60",
                )
            ]
            out.append(line(label, *nums, *(fmt(v) for v in [*means, *values])))
            records.append([label, *nums, *means, *values])
        drops = []
        if gate:
            out += [
                "",
                *hdr(
                    "제거한 헤드",
                    "미개입 정답",
                    "원본 손실",
                    "개입 정답",
                    "A 손실",
                    "A 기준 D",
                    "A−정답 D",
                    "기준 유지",
                ),
            ]
            for b, t in enumerate(z["lesions"]):
                u = z["choices"][f"drop{b}.0"]
                nums = [
                    u["won"],
                    u["lost"],
                    t["contrast"]["won"],
                    t["contrast"]["lostA"],
                ]
                ds = [
                    z["metrics"][key]["scores"][f"d{b}"]["value"]
                    if key in z["metrics"]
                    else None
                    for key in ("A-ref", "A-gold")
                ]
                out.append(
                    line(
                        f"{8 * b}~{8 * b + 7}",
                        *nums,
                        *map(fmt, ds),
                        "유지" if t["intact"] else "미달",
                    )
                )
                drops.append([*nums, *ds, t["intact"]])
        dest.append(
            {
                "name": token(i),
                "eligible": a["pass"],
                "items": records,
                "drops": drops,
                "passed": z["passed"]
                if gate
                else [k for k, v in z["pass"].items() if v],
            }
        )
    return dest, "\n".join(out) + "\n"


def history(d):
    out = make_head(TAGS[1], "두 위치와 네 종류의 상태 갱신")
    out += [
        "행마다 3,072개 입력을 비교했다. N은 58번을 유지한 배경이고 F는 58번을 이미 옮긴 배경이다. 안쪽과 반대는 정답 글자와 비교한 경쟁자다. 일반은 61번 교체 후 제약 없는 실행, 누적은 36·38층의 앞선 쓰기만 연 실행이다. 각 R은 원본에서 목표까지 제곱오차가 줄어든 비율이다.",
        "",
        "두 마스크는 36층과 38층 순이다. 비트 1·2·4·8은 61번의 키·값·감쇠·쓰기율, 16·32는 62번의 키·값이다. 음수는 같은 크기로 직교 회전한 키·값 대조다. 변화 일치는 일반 목표와 기준의 단독 1위가 달라진 문항 중 목표를 재현한 수다. 역전 일치는 두 지시에서 정오가 뒤집히고 두 단독 1위까지 재현한 쌍의 수다.",
    ]
    dest = []
    for i, t in enumerate(d["parts"]):
        for bg in ("n", "f"):
            s = t["backgrounds"][bg]
            title = f"문맥 {i + 1} · {bg.upper()}"
            out += [
                "",
                "## " + title,
                "",
                *hdr(
                    "36 / 38",
                    "일반 안쪽",
                    "일반 반대",
                    "누적 안쪽",
                    "누적 반대",
                    "정답",
                    "동점",
                    "획득",
                    "손실",
                    "변화 일치",
                    "역전 일치",
                ),
            ]
            items = []
            for a, b in scan.ROUTES:
                k = f"{a}.{b}"
                vals = [
                    s[target]["metrics"][gap]["scores"][k]["value"]
                    for target in ("natural", "history")
                    for gap in ("near", "far")
                ]
                c = s["natural"]["choices"]
                z = c["paths"][k]
                nums = [
                    z[f]
                    for f in ("won", "ties", "gained", "lost", "matched", "bothMatch")
                ]
                den = [c["goal"][f] for f in ("moves", "reverse")]
                out.append(
                    line(
                        f"{a} / {b}",
                        *map(fmt, vals),
                        *nums[:4],
                        *(
                            f"{x}/{y}" if y else "–"
                            for x, y in zip(nums[4:], den, strict=True)
                        ),
                    )
                )
                items.append([a, b, *vals, *nums, *den])
            dest.append(
                {
                    "name": title,
                    "items": items,
                    "eligible": t["eligibility"]["eligible"],
                    "passed": d["common"],
                }
            )
    return dest, "\n".join(out) + "\n"


def render(root=ROOT):
    tables = {}
    data = []
    for i, tag in enumerate(TAGS):
        doc = json.loads((root / f"pivot-{tag}.json").read_bytes())
        check(
            doc["spec"] == json.loads((root / f"pivot-{tag}-inputs.json").read_bytes()),
            "record identity",
        )
        check(doc["tests"] == (756, 1968, 3636)[i], "family")
        rows, md = history(doc) if i == 1 else languages(doc, i == 2)
        data.append(rows)
        tables[f"PIVOT_{tag.upper()}_TABLES.md"] = md
    html = (root / "pivot-lettergate.html.in").read_text()
    check(html.count("@@DATA@@") == 1, "one payload")
    return tables, html.replace("@@DATA@@", wire(data))


if __name__ == "__main__":
    tables, html = render()
    for f, s in tables.items():
        full.atomic(ROOT / f, s)
    full.atomic(ROOT / "pivot-lettergate.html", html)
