"""Public tables of pooled outcomes. Keep the case browser and raw file local."""

import json
import math

from experiments.cale import full
from experiments.cale import pivot_last_reads_report as r
from experiments.cale.causal_stats import check

p = r.p
FIELDS = (
    "won",
    "gained",
    "lost",
    "ties",
    "reverse",
    "shared",
    "matched",
    "new",
    "same",
)
METRICS = ("near", "far")


def validate(d):
    check(d["arms"] == list(p.ARMS) and len(d["contexts"]) == 2, "layout")
    check(d["results"] == r.analyze(d["contexts"]), "assessment")
    for c in d["contexts"]:
        for bg, (lo, hi) in {**p.PAIRS, "j": ("native", "joint")}.items():
            choices = c["decisions"][bg]
            keys = set(
                p.ARMS if bg == "j" else (*r.BASIS, *(bg + "." + k for k in p.ROUTES))
            )
            check(set(choices) == keys, "condition list")
            check(
                choices[hi]["reverse"] == sum(bg in row["which"] for row in c["cases"]),
                "cases",
            )
            for counts in choices.values():
                check(
                    all(
                        type(counts[k]) is int and 0 <= counts[k] <= 3072
                        for k in FIELDS
                    )
                    and counts["won"]
                    == choices[lo]["won"] + counts["gained"] - counts["lost"]
                    and counts["reverse"] == counts["shared"] + counts["new"]
                    and counts["matched"] <= counts["shared"] <= choices[hi]["reverse"],
                    "counts",
                )
        for ex in c["cases"]:
            letters = ex["letters"]
            check(
                len(ex["indices"]) == 4
                and ex["indices"][2] in (0, 1)
                and len(letters) == 6
                and letters.isascii()
                and letters.isalpha()
                and letters.isupper()
                and letters[5 * ex["indices"][2]] == ex["target"]
                and set(ex["which"]) <= {"n", "f", "j"}
                and ex["which"]
                and all(
                    len(ex[k]) == len(p.ARMS) and all(len(v) == 2 for v in ex[k])
                    for k in ("winners", "lead", "ties")
                )
                and all(type(t) is int and t >= 0 for ids in ex["winners"] for t in ids)
                and all(type(t) is bool for ids in ex["ties"] for t in ids)
                and all(math.isfinite(t) for row in ex["lead"] for t in row),
                "case",
            )
        for m in r.METRICS:
            for bg in p.PAIRS:
                vals = c[m]["paths"][bg]["values"]
                check(
                    set(vals) == set(p.ROUTES)
                    and all(math.isfinite(v["value"]) for v in vals.values())
                    and vals["m0"]["value"] == 0
                    and vals["m63"]["value"] == 1,
                    "route endpoints",
                )


def line(*args):
    return "| " + " | ".join(map(str, args)) + " |"


def header(*args):
    return (line(*args), line("---", *(["---:"] * (len(args) - 1))))


def levels(x):
    if x == 0:
        return "없음"
    if x == 63:
        return "전체"
    return "·".join(str(i) for i in p.LEVELS if x & (1 << (i - 34)))


def tables(d):
    validate(d)
    text = [
        "# 마지막 토큰이 읽는 위치와 층별 결과",
        "",
        "[실험 판정](PIVOT_LAST_READS.md) · [사전 기준](pivot_last_reads.py) · [독립 검산](../../tests/test_cale_pivot_last_reads_audit.py)",
        "",
        "61과 62 열은 두 번째 줄바꿈의 상태를 교체한 실행에서 각 위치를 읽는 층이다. 다른 층에서는 기준 실행의 해당 위치를 읽는다. 63번 위치는 각 경로에서 다시 계산한 값을 이어 쓴다. ①과 ②는 두 문맥이다. ‘통과’는 두 문맥과 두 후보에서 모두 통과한 경우다.",
        "",
        "복원 지수는 기준에서 목표까지의 제곱거리가 얼마나 줄었는지 나타낸다. 문맥마다 3,072개 입력에서 단독 정답 수, 증가와 감소, 공동 1위를 센다. 1,536쌍에서는 양방향 정오 역전, 목표와 공통인 역전, 공통 역전 중 두 단독 1위까지 일치한 쌍, 새 역전을 센다. 마지막 열은 모든 입력에서 목표와 단독 1위가 같은 수다.",
    ]
    for bg, label in (
        ("n", "첫 줄바꿈을 유지한 N → S"),
        ("f", "첫 줄바꿈을 교체한 F → J"),
    ):
        text.extend(
            [
                "",
                "## " + label,
                "",
                *header(
                    "경로", "61", "62", "① 안쪽", "① 반대", "② 안쪽", "② 반대", "판정"
                ),
            ]
        )
        for k, (x, y) in p.ROUTES.items():
            passed = k in d["results"]["paths"][bg]
            flag = "기준점" if k in ("m0", "m63") else ("통과" if passed else "–")
            v = [
                c[m]["paths"][bg]["values"][k]["value"]
                for c in d["contexts"]
                for m in METRICS
            ]
            text.append(line(k, levels(x), levels(y), *(f"{z:.4f}" for z in v), flag))
        text.extend(
            [
                "",
                "### 각 문맥의 결정",
                "",
                *header(
                    "조건",
                    "정답",
                    "증가",
                    "감소",
                    "동점",
                    "역전",
                    "공통",
                    "두 답",
                    "신규",
                    "단독 일치",
                ),
            ]
        )
        for i, c in enumerate(d["contexts"], 1):
            for k in p.ROUTES:
                a = c["decisions"][bg][bg + "." + k]
                text.append(line(f"{i}.{k}", *(a[t] for t in FIELDS)))
    text.extend(
        [
            "",
            "## 원본 N에서 두 줄바꿈 교체 J까지",
            "",
            "아래는 각 조건을 원본과 비교한다. 위의 F → J와 기준이 다르다. 가중치 변경 뒤의 N, J도 각각 개입 전 N과 비교한다.",
            "",
            *header(
                "조건",
                "정답",
                "증가",
                "감소",
                "동점",
                "역전",
                "공통",
                "두 답",
                "신규",
                "단독 일치",
            ),
        ]
    )
    for i, c in enumerate(d["contexts"], 1):
        for k in r.BASIS:
            row = c["decisions"]["j"][k]
            text.append(line(f"{i}.{k}", *(row[t] for t in FIELDS)))
    return "\n".join(text) + "\n"


def compact(d):
    validate(d)
    groups = []
    for c in d["contexts"]:
        out = {"cases": c["cases"], "scores": {}, "counts": {}}
        for m in r.METRICS:
            data = c[m]
            vals = {
                bg: {k: v["value"] for k, v in group["values"].items()}
                for bg, group in data["paths"].items()
            }
            for cat in ("weights", "values"):
                vals[cat] = {k: v["value"] for k, v in data[cat].items()}
            out["scores"][m] = vals
        for bg, data in c["decisions"].items():
            out["counts"][bg] = {k: {t: v[t] for t in FIELDS} for k, v in data.items()}
        groups.append(out)
    return {
        "groups": groups,
        "arms": d["arms"],
        "outcome": d["results"],
        "routes": p.ROUTES,
        "mates": r.MATES,
    }


def render(d):
    page = (p.ROOT / "pivot-last-reads.html.in").read_text()
    check(page.count("__DATA__") == 1, "template")
    payload = json.dumps(compact(d), separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    return page.replace("__DATA__", payload)


if __name__ == "__main__":
    report = json.loads((p.ROOT / "pivot-last-reads.json").read_bytes())
    full.atomic(p.ROOT / "PIVOT_LAST_READS_TABLES.md", tables(report))
    full.atomic(p.ROOT / "pivot-last-reads.html", render(report))
