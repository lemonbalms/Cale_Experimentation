"""Exploratory factorial readout after the primary analysis. No refitting."""

import json
from collections import Counter

import numpy as np

from experiments.cale import pivot_readpair_report as r
from experiments.cale.pivot_readsplit_view import append, table

p = r.p


def predict(z, parts):
    # At fixed roads 48 each arm includes the base once.
    if len(parts) < 2 or len(set(parts)) != len(parts):
        raise ValueError("partition")
    return sum(z[k] - z["m48"] for k in parts) + z["m48"]


def events(delta, actual, mask):
    hit = (delta > 0) & mask
    yes = (actual > 0) & mask
    return tuple(int(a.sum()) for a in (yes, yes & hit, ~yes & hit, yes & ~hit))


def boundary(v):
    wins = r.r.stats.wins(v["native"])
    selected = {k: wins & (r.r.prior.identity(z) == 32) for k, z in v.items()}
    bits = ("m48", "only.p2.1", "rest.p2.1", "m63")
    pop = selected["m63"]
    patterns = Counter(
        "".join(str(int(b)) for b in q)
        for q in np.stack([selected[k][pop] for k in bits]).T
    )
    gaps = {k: z[..., 9] - z[..., 0] for k, z in v.items()}
    truth = gaps["m63"]
    parts = {k: [f"only.{k}.1", f"rest.{k}.1"] for k in p.PAIRS}
    parts["separate"] = ["only.h2.1", "only.h3.1", "rest.p2.1"]
    result = {}
    for k, labels in parts.items():
        pred = predict(gaps, labels)
        result[k] = {
            "mae": float(np.abs(truth - pred)[wins].mean()),
            "raw": events(pred, truth, wins),
            "adjusted": [
                events(pred - gaps["native"] - g, truth - gaps["native"] - g, wins)
                for g in p.GAPS
            ],
        }
    return {"patterns": patterns, "result": result, "n": int(wins.sum())}


def render(root):
    doc = json.loads((root / "pivot-readpair.json").read_bytes())
    batches = []
    for j in range(3):
        y, digest, *_ = r.shard(root, j)
        if digest != doc["hashes"][j]:
            raise ValueError("wrong shard")
        batches.append(y)
    all_rows = np.stack(batches, axis=3).reshape(p.N, len(p.ARMS), 192, 14)
    out = [
        "# 마지막 위치에서 두 신호를 더하면 선택을 설명할 수 있는가",
        "",
        "[본 실험](PIVOT_READPAIR.md) · [탐색 코드](pivot_readpair_boundary.py) · [검산](../../tests/test_cale_pivot_readpair_boundary.py)",
        "",
        "이 분석은 결과를 본 뒤 추가했다. 같은 입력을 다시 사용했으므로 독립 재현으로 세지 않는다. 48의 두 경로를 고정하고, A와 정답의 점수 차이를 각 경로에서 측정한다. 두 묶음일 때 예측값은 ‘쌍을 추가한 값 + 나머지를 추가한 값 − 48의 값’이다. 2번, 3번, 나머지를 따로 합칠 때는 48의 값을 두 번 뺀다. 계수 학습은 없다.",
        "",
        "네 자리 표기는 48만, 48과 2·3번, 48과 나머지, 전체 개입 순으로 A가 단독 1위면 1이다. 표의 수식 검산은 A가 정답보다 높은지만 비교한다. 타 토큰이 두 토큰보다 높은 경우가 포함될 수 있다. 각 지시문에서 원래 맞힌 문항을 사용하므로 두 지시문 공통 정답에 한정한 본 실험 보정표와 분모가 다르다.",
        "",
    ]
    for lang, start in (("한국어", 0), ("영어", 5)):
        d = boundary({k: all_rows[start : start + 3, i] for i, k in enumerate(p.ARMS)})
        key = (
            ", ".join(f"{k} {v}건" for k, v in sorted(d["patterns"].items())) or "없음"
        )
        out += [
            f"## {lang} · 원래 맞힌 {d['n']}문항",
            "",
            f"전체 개입에서 A로 바뀐 경우의 구성은 {key}.",
            "",
            *table(
                [
                    "나눈 헤드",
                    "평균 절대 오차",
                    "실제 초과",
                    "일치",
                    "추가",
                    "누락",
                    "차이 4 실제 초과",
                    "일치",
                    "추가",
                    "누락",
                ]
            ),
        ]
        for k, row in d["result"].items():
            name = (
                "2, 3, 나머지"
                if k == "separate"
                else f"{k[1:]}–{int(k[1:]) + 1}, 나머지"
            )
            append(out, name, f"{row['mae']:.4f}", *row["raw"], *row["adjusted"][2])
        out += [
            "",
            "### 기준점별 변화",
            "",
            "초기 정답과 A의 차이를 각 기준점에 맞춘 가상 출력이다. 항목은 실제 초과 / 일치 / 추가 / 누락 순서다.",
            "",
            *table(["초기 차이", "2·3번 묶음과 나머지", "세 부분으로 분해"]),
        ]
        for j, g in enumerate(p.GAPS):
            append(
                out,
                g,
                *[
                    " / ".join(map(str, d["result"][k]["adjusted"][j]))
                    for k in ("p2", "separate")
                ],
            )
        out += [""]
    return "\n".join(out)


if __name__ == "__main__":
    (p.ROOT / "PIVOT_READPAIR_BOUNDARY.md").write_text(render(p.ROOT))
