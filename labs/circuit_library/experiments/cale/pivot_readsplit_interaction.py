"""Descriptive decomposition of four completed interventions. No selection tests."""

import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.cale import pivot_lagtap as l
from experiments.cale import pivot_readsplit as h
from experiments.cale.causal_stats import check

ROOT = Path(__file__).resolve().parent


def decompose(a, b, c, d):
    """Intact, deletion only here, deletion everywhere else, complete deletion."""
    x = np.stack([a, b, c, d]).astype(np.float64)
    check(np.isfinite(x).all() and x.shape[1] == 192, "finite four-way panel")
    x = x.reshape(4, 192, -1)
    a, b, c, d = x
    energy = (a * a).sum()
    check(energy > 0, "nonzero effects")
    dot = lambda v: float((v * a).sum() / energy)
    norm = lambda v: float(np.sqrt((v * v).sum() / energy))
    direct = a - b
    rescue = c - d
    rest = a - c
    other = b - d
    diff = direct - rescue
    first = (direct + rescue) / 2
    second = (rest + other) / 2
    check(
        np.allclose(first + second, a - d, rtol=0, atol=1e-8)
        and np.allclose(diff, rest - other, rtol=0, atol=1e-8),
        "factor consistency",
    )
    perpendicular = b - a * dot(b)
    check(
        abs(dot(perpendicular)) < 1e-10
        and abs(norm(b) ** 2 - dot(b) ** 2 - norm(perpendicular) ** 2) < 1e-8,
        "orthogonal residual",
    )
    # Compare loss when the complementary route exists with reinstatement without it.
    return {
        "first": dot(direct),
        "restore": dot(rescue),
        "avg": dot(first),
        "rest": dot(second),
        "total": dot(a - d),
        "interaction": norm(diff),
        "parallel": dot(b),
        "orthogonal": norm(perpendicular),
        "blocks": [decompose_block(a[k : k + 96], diff[k : k + 96]) for k in (0, 96)],
    }


def decompose_block(a, diff):
    den = (a * a).sum()
    return None if den == 0 else float(np.sqrt((diff * diff).sum() / den))


def data(root, number, key, hashes):
    rows = []
    check(len(hashes) == 3 and len(set(hashes)) == 3, "ordered shards")
    for i, digest in enumerate(hashes):
        raw = (root / f"pivot-{number}/chain-{i}.json").read_bytes()
        check(hashlib.sha256(raw).hexdigest() == digest, "trajectory hash")
        x = json.loads(raw)
        check(x["job"] == i, "shard")
        rows.append([r[key] for r in x["rows"]])
    return np.asarray(rows, dtype=float)


def assess(root):
    lag = json.loads((root / "pivot-lagtap.json").read_bytes())
    read = json.loads((root / "pivot-readsplit.json").read_bytes())
    a = data(root, 771, "scores", lag["sources"])
    q = data(root, 776, "scores", read["hashes"])
    check(
        a.shape == (3, 32, len(l.ARMS), 64, 9)
        and q.shape == (3, 10, len(h.ARMS), 64, 14),
        "axes",
    )
    y = (
        a.reshape(3, 2, 2, 2, 2, 2, len(l.ARMS), 32, 2, 9)
        .transpose(1, 6, 2, 7, 0, 3, 5, 8, 4, 9)
        .reshape(2, len(l.ARMS), 192, -1, 9)
    )
    z = q.transpose(1, 2, 3, 0, 4).reshape(10, len(h.ARMS), 192, 14)
    out = {}
    for i, part in enumerate(y):
        tab = dict(zip(l.ARMS, part, strict=True))
        for bg, (lo, hi) in l.PAIRS.items():
            values = lag["parts"][i]["backgrounds"][bg]["metrics"]
            for k, col in (("near", 1), ("far", 2)):

                def contrast(prefix, table=tab, low=lo, high=hi, j=col):
                    v = table[prefix + high] - table[prefix + low]
                    return v[..., 0] - v[..., j]

                dec = decompose(*(contrast(p) for p in ("", "row1.", "rest.", "all1.")))
                for name, loss in (
                    ("D", 1 - dec["parallel"] ** 2 - dec["orthogonal"] ** 2),
                    ("T", 1 - dec["first"] ** 2 - dec["orthogonal"] ** 2),
                ):
                    check(
                        abs(values[k]["scores"][name]["row1"]["value"] - loss) < 1e-7,
                        "earlier recovery",
                    )
                out[f"F{i + 1} · {bg.upper()} · {k}"] = dec
    for i in (0, 1, 2, 5, 6, 7):
        lang, role = h.ROWS[i]
        for j in range(4):
            for k in ("A-gold", "A-ref"):
                x = (
                    z[i, :, :, 9] - z[i, :, :, 0]
                    if k == "A-gold"
                    else 3 * z[i, :, :, 9] - z[i, :, :, 10:13].sum(-1)
                )
                tab = dict(zip(h.ARMS, x, strict=True))
                xx = [tab["m63"] - tab["native"]]
                for scope in ("last", "prefix", "drop"):
                    xx.append(tab[f"{scope}{j}.1"] - tab[f"{scope}{j}.0"])
                dec = decompose(*xx)
                expected = read["rows"][i]["metrics"][k]["extended"][f"last{j}"][
                    "value"
                ]
                check(
                    abs(1 - dec["parallel"] ** 2 - dec["orthogonal"] ** 2 - expected)
                    < 1e-7,
                    "earlier lesion",
                )
                out[f"{lang.upper()} · {role} · {8 * j}~{8 * j + 7} · {k}"] = dec
    check(len(out) == 56, "descriptive comparisons")
    return out


def markdown(records):
    lines = [
        "# 차단과 복원은 같은 크기로 작용했는가",
        "",
        "[한 칸 전 계수](PIVOT_LAGTAP.md) · [38층 헤드](PIVOT_READSPLIT.md) · [계산](pivot_readsplit_interaction.py) · [검산](../../tests/test_cale_pivot_readsplit_interaction.py)",
        "",
        "**추가 탐색이다.** 첫 64세트의 필터 차이를 확인한 뒤 정했다. 원래 정한 검정이나 기각 기준을 수정하지 않았다. 아래의 56개 비교는 서로 독립적인 56회 재현으로 셀 수 없다.",
        "",
        "F1·F2는 두 문맥이다. 관심 위치는 한 칸 전 필터의 62번 출력이다. 한국어와 영어의 위치별 비교는 38층의 마지막 위치가 대상이다. 지표와 배경은 각 실험의 정의를 따른다. 서로 다른 두 시험의 점수를 합치지 않는다.",
        "",
        "각 문항에서 개입 전후의 점수 차이를 계산해 한 벡터로 모았다. 원래 벡터를 a, 관심 위치만 차단한 벡터를 b, 그 위치만 남긴 벡터를 c, 전부 차단한 벡터를 d라 쓴다. 각 위치에서 지정한 가중치만 조작했다.",
        "",
        "- 차단과 복원은 각각 a−b, c−d를 a에 사영한 계수다. 음수면 원래 효과와 반대 방향이다. 두 순서의 평균과 나머지 위치의 평균을 더하면 전체 차단의 사영과 일치한다.",
        "- 상호작용은 두 차이의 불일치 크기 ‖a−b−c+d‖ / ‖a‖다. 0이면 두 위치에 대한 효과가 더해진다. 수치 오차와 비선형 연산의 효과를 구분하지는 못한다. 괄호 안은 각 96세트의 값이다.",
        "- 잔여 평행과 수직은 b를 원래 방향과 직교 방향으로 분해한 결과다. 전자는 부호가 있는 사영 계수, 후자는 수직 성분의 길이를 ‖a‖로 나눈 값이다. D는 1에서 이 두 값의 제곱을 뺀 값이다.",
        "",
        "| 조건 | 차단 | 복원 | 평균 | 나머지 | 전체 | 상호작용 (두 묶음) | 잔여 평행 | 잔여 수직 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, v in records.items():
        ratios = [
            format(v[x], ".4f")
            for x in (
                "first",
                "restore",
                "avg",
                "rest",
                "total",
                "interaction",
                "parallel",
                "orthogonal",
            )
        ]
        ratios[5] += (
            " ("
            + " / ".join("—" if t is None else f"{t:.3f}" for t in v["blocks"])
            + ")"
        )
        lines.append("| " + " | ".join([k, *ratios]) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    records = assess(ROOT)
    (ROOT / "PIVOT_READSPLIT_INTERACTIONS.md").write_text(markdown(records))
    print(len(records), "four-way checks")
