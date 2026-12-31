"""Secondary audit of final two-row arithmetic without altering any hidden state."""

import json

import numpy as np

from experiments.cale import pivot_readstage_report as r
from experiments.cale.causal_stats import check
from experiments.cale.pivot_readsplit_view import append, table

p = r.p


def rounded(a):
    """Round finite doubles directly to nearest BF16 with ties to even."""
    x = np.asarray(a, dtype=float)
    check(np.isfinite(x).all() and (np.abs(x) < 2.0**127).all(), "readout range")
    step = np.ldexp(np.ones_like(x), np.maximum(np.frexp(x)[1] - 8, -133))
    return np.rint(x / step) * step


def measure(t, b, mask):
    truth = t["15"]
    ref = b["15"]
    out = {}
    for rule in p.RULES:
        ideal = r.estimate(t, rule)
        low = r.estimate(b, rule)
        # Only the final two scores change. Hold the ordinary target fixed
        # for the mixed comparison and recompute it in the symmetric test.
        wrong = (low > 0) != (ref > 0)
        changed = (ideal > 0) != (ref > 0)
        both = (ideal > 0) != (truth > 0)
        at_mixer = t["mixer." + rule]

        def n(x):
            return int((mask & x).sum())

        def avg(x):
            return float(np.abs(x[mask]).mean())

        out[rule] = {
            "base": n(wrong),
            "rescued": n(wrong & ~changed),
            "introduced": n(~wrong & changed),
            "fixedTruth": n(changed),
            "recomputed": n(both),
            "highTargetChange": n((ref > 0) != (truth > 0)),
            "ordinaryMAE": avg(low - ref),
            "pairedMAE": avg(ideal - truth),
            "castAtMixer": avg(at_mixer - ideal),
            "mixerMAE": avg(at_mixer - truth),
            "unroundedTies": n(truth == 0),
            "ties": n(ref == 0),
            "mixerWrong": n((at_mixer > 0) != (truth > 0)),
        }
    return out


def evaluate(root, doc):
    records = []
    discrepancies = []
    for j in range(3):
        data = (root / f"pivot-801/chain-{j}.json").read_bytes()
        check(r.v.old.sha(data) == doc["hashes"][j], "bindings")
        raw = json.loads(data)["rows"]
        a = np.array([z["readout"] for z in raw])
        z = np.array([z["scores"] for z in raw])
        check(a.shape == (p.N, len(p.ARMS), 64, 2), "FP64 shape")
        cols = z[..., [0, 9]]
        check(np.array_equal(rounded(cols), cols), "stored BF16")
        check(
            np.array_equal(a[:, 0], a[:, 1])
            and np.array_equal(a[:, p.ARMS.index("1")], a[:, p.ARMS.index("undo")]),
            "identity",
        )
        discrepancies.append(rounded(a) - cols)
        records.append(
            np.stack(
                (a[..., 1] - a[..., 0], cols[..., 1] - cols[..., 0], r.stats.wins(z)),
                axis=-1,
            )[1:37]
        )
    all_rows = (
        np.stack(records, axis=3)
        .reshape(4, 9, len(p.ARMS), 192, 3)
        .transpose(1, 2, 0, 3, 4)
        .reshape(9, len(p.ARMS), 768, 3)
    )
    err = np.stack(discrepancies)
    results = {}
    for i, lang in enumerate(("ko", "ko2", "en")):
        y = all_rows[3 * i : 3 * i + 3].swapaxes(0, 1)
        high, base = (dict(zip(p.ARMS, y[..., col], strict=True)) for col in (0, 1))
        mask = y[0, :, :, 2].astype(bool)
        q = measure(high, base, mask)
        case = doc["results"][lang]["choices"]
        check(
            int(mask.sum()) == case["eligible"]
            and all(
                sum(case["predictions"][name]["score"]["gap"][2:]) == x["base"]
                and x["fixedTruth"] == x["base"] - x["rescued"] + x["introduced"]
                for name, x in q.items()
            ),
            "paired comparison",
        )
        results[lang] = q
    return results, (int((err != 0).sum()), err.size, float(np.abs(err).max()))


def render(root):
    doc = json.loads((root / "pivot-readstage.json").read_bytes())
    reports, (n, total, maximum) = evaluate(root, doc)
    s = [
        "# 마지막 두 점수를 더 높은 정밀도로 읽으면 무엇이 달라지나",
        "",
        "[본 판정](PIVOT_READSTAGE.md) · [계산 코드](pivot_readstage_precision.py) · [독립 검산](../../tests/test_cale_pivot_readstage_precision.py)",
        "",
        "보조 검산이다. 주 분석의 입력과 판정은 그대로 뒀다. 어휘 행렬에 들어가는 상태와 같은 가중치에서 정답과 A에 해당하는 두 행의 내적만 FP64로 다시 계산했다. 다른 어휘의 순위는 다시 구하지 않았다. 이 표는 A 점수가 정답을 초과하는지만 다룬다. 동점은 초과가 아니다.",
        "",
        f"반올림 검산에는 이전 64문항의 반복 측정과 대조 문항을 포함했다. FP64 결과를 가장 가까운 BF16으로 되돌렸을 때 원래 저장값과 다른 수는 {n:,}/{total:,}개, 최대 절대 오차는 {maximum:.8g}였다. 이 차이는 마지막 행렬곱의 누산 방식에도 영향을 받는다.",
        "",
        "아래 표는 주 분석에서 원래 정답인 항목만 비교한다. 원본은 BF16로 얻은 부분 점수와 전체 개입을 모두 사용한다. 예측만 바꾸면 부분 점수의 정밀도만 높인다. 양쪽을 바꾸면 전체 개입의 기준 점수도 FP64로 다시 읽는다. 해결·추가는 예측만 바꿨을 때 사라지거나 새로 생긴 불일치다.",
        "",
        *table(
            [
                "문구",
                "공식",
                "원본 불일치",
                "해결",
                "추가",
                "예측만 변경",
                "양쪽 변경",
                "기준 판정 변화",
                "원본 동점",
                "FP64 동점",
            ]
        ),
    ]
    for lang, q in reports.items():
        for key, row in q.items():
            append(
                s,
                lang,
                key,
                *(
                    row[k]
                    for k in (
                        "base",
                        "rescued",
                        "introduced",
                        "fixedTruth",
                        "recomputed",
                        "highTargetChange",
                        "ties",
                        "unroundedTies",
                    )
                ),
            )
    s += [
        "",
        "## 평균 절대 오차",
        "",
        "‘혼합 뒤 변환 차이’는 두 계산의 차이다. 하나는 FP64로 읽은 부분 점수를 합치고, 다른 하나는 마지막 혼합 상태를 합쳐 모델 정밀도로 한 번 변환한 다음 FP64로 읽는다. 출력 행렬은 선형이고 각 공식의 계수 합은 1이다. 따라서 이 비교는 합친 숨은 상태를 다시 저장할 때 발생한 수치 차이에 민감하다. ‘변환 후 오차’는 후자를 FP64 기준과 대조한 값이다.",
        "",
        *table(
            [
                "문구",
                "공식",
                "원본",
                "양쪽 변경",
                "혼합 뒤 변환 차이",
                "변환 후 오차",
                "변환 후 불일치",
            ]
        ),
    ]
    for lang, q in reports.items():
        for key, row in q.items():
            append(
                s,
                lang,
                key,
                *(
                    f"{row[k]:.6f}"
                    for k in ("ordinaryMAE", "pairedMAE", "castAtMixer", "mixerMAE")
                ),
                row["mixerWrong"],
            )
    return "\n".join(s) + "\n"


if __name__ == "__main__":
    (p.ROOT / "PIVOT_READSTAGE_PRECISION.md").write_text(render(p.ROOT))
