"""Exploratory cross-prompt transfer of individual causal score changes."""

import json
from collections import defaultdict
from dataclasses import dataclass
from math import comb

from experiments.cale import pivot_routeatom_report as r
from experiments.cale.causal_stats import check
from experiments.cale.pivot_readsplit_view import append, show, table

p = r.p
SPLIT = 384
MIN_LISTS = 8


@dataclass(frozen=True)
class Edit:
    stem: int
    language: str
    slot: str
    removed: int
    introduced: int
    forward: float
    reverse: float

    @property
    def key(self):
        return self.slot, self.removed, self.introduced


def read(root, doc):
    """Recover the same rank matching as the experiment from raw ids only."""
    events = []
    for shard in range(3):
        data = (root / f"pivot-816/chain-{shard}.json").read_bytes()
        check(r.audit.prior.old.sha(data) == doc["hashes"][shard], "raw hash")
        for n, row in enumerate(json.loads(data)["rows"][1:37]):
            cohort, role = divmod(n, 9)
            z = dict(zip(p.ARMS, row["scores"], strict=True))
            routers = row["routers"]
            for j, goal in enumerate(routers["heads"]["ids"]):

                def gap(key, index=j, scores=z):
                    y = scores[key][index]
                    return y[9] - y[0]

                stem = cohort * 192 + 3 * j + shard
                for term in p.TERMS:
                    ids = routers[term]["ids"][j]
                    outgoing = [rank for rank, k in enumerate(ids) if k not in goal]
                    incoming = [k for k in goal if k not in ids]
                    for rank, added in zip(outgoing, incoming, strict=True):
                        slot = f"{term}.{rank}"
                        events.append(
                            Edit(
                                stem,
                                p.PRIMARY[role][0],
                                slot,
                                ids[rank],
                                added,
                                gap("one." + slot) - gap(r.B),
                                gap("member") - gap("omit." + slot),
                            )
                        )
    return events


def learn(events):
    """Only KO original, first two cohorts. Count distinct stems before pooling."""
    cells = defaultdict(list)
    slots = defaultdict(list)
    for e in events:
        if e.language == "ko" and e.stem < SPLIT:
            cells[e.key].append(e)
            slots[e.slot].append(e.forward)
    means = {k: sum(a) / len(a) for k, a in slots.items()}
    valid = {k: a for k, a in cells.items() if len({x.stem for x in a}) >= MIN_LISTS}
    return (
        means,
        {k: sum(x.forward for x in a) / len(a) for k, a in valid.items()},
        valid,
    )


def evaluate(events, means, entries, lang, direction):
    seen = [e for e in events if e.stem >= SPLIT and e.language == lang]
    selected = [e for e in seen if e.key in entries]
    zero, slot, full = 0.0, 0.0, 0.0
    differences = [0.0] * SPLIT
    blocks = [set() for _ in range(4)]
    for e in selected:
        target = getattr(e, direction)
        j = e.stem - SPLIT
        blocks[j // 96].add(j)
        null = (target - means[e.slot]) ** 2
        value = (target - entries[e.key]) ** 2
        differences[j] += null - value
        zero += target**2
        slot += null
        full += value
    pos = sum(v > 0 for v in differences)
    neg = sum(v < 0 for v in differences)
    n = pos + neg
    prob = sum(comb(n, j) for j in range(neg + 1)) / (2**n)
    covered = list(map(len, blocks))
    ok = (
        min(covered) >= 10
        and all(sum(differences[i : i + 96]) > 0 for i in range(0, SPLIT, 96))
        and prob < 0.025 / 6
    )
    return [
        len(seen),
        len(selected),
        sum(covered),
        min(covered),
        1 - full / zero if zero else None,
        1 - full / slot if slot else None,
        pos,
        neg,
        prob,
        ok,
    ]


def tabulate(events):
    means, entries, training = learn(events)
    out = [
        "# 어떤 전문가 교체 효과가 새 목록에서도 반복되는가",
        "",
        "[주 실험](PIVOT_ROUTEATOM.md) · [분석 코드](pivot_routeatom_identity.py) · [검산](../../tests/test_cale_pivot_routeatom_identity.py)",
        "",
        "이 분석은 주 검정과 분리한 탐색이다. 원본 정오에 관계없이 A가 없는 세 형태에서 실제로 번호가 달라진 경우만 썼다. 한국어 원문 첫 384세트에서 합산 항·순위·빠진 번호·들어온 번호가 같은 교체가 8개 이상의 서로 다른 목록에서 발생하면 그 평균 효과를 고정했다. 효과는 교체 후 A−정답 점수 차이에서 교체 전 값을 뺀 것이다.",
        "",
        "나머지 384세트만 세 문구에서 평가했다. 대조는 같은 학습 구간에서 항과 순위만으로 평균을 낸 예측이다. 둘 다 같은 평가 사례를 썼다. 역방향에서는 집합을 전부 교체한 값에서 한 곳만 원복한 값을 뺐다. 한 곳만 바뀐 경우에는 두 방향이 같아 독립 재현으로 세지 않는다.",
        "",
        "R은 항상 0을 예측하거나 항·순위만으로 예측했을 때보다 줄어든 제곱오차 비율이다. 양과 음은 항·순위 예측 대비 오차가 감소하거나 증가한 목록 수다. 각 96세트에서 10세트 이상이 포함되고 오차가 평균적으로 줄며, 단측 대응 부호검정 p < 0.025/6일 때만 통과다. 범위 밖의 교체는 제외했다.",
        "",
        f"고정한 항목은 {len(entries)}개다.",
        "",
        *table(
            [
                "문구",
                "방향",
                "교체 수",
                "해당 교체",
                "해당 목록",
                "묶음 최소",
                "R 대 0",
                "R 대 항·순위",
                "양",
                "음",
                "p",
                "통과",
            ]
        ),
    ]
    for lang in r.LANG:
        for key, label in (("forward", "교체"), ("reverse", "원복")):
            x = evaluate(events, means, entries, lang, key)
            append(
                out,
                lang,
                label,
                *x[:4],
                show(x[4]),
                show(x[5]),
                *x[6:8],
                format(x[8], ".5g"),
                "예" if x[9] else "아니요",
            )
    out.extend(
        [
            "",
            "## 반복 횟수 상위 열 항목",
            "",
            "발견 구간의 서로 다른 목록 수 내림차순이다. 순위는 1부터, 전문가 번호는 0부터 센다. 평가 열은 교체 건수와 관측한 평균 효과다. 개별 항목별 통계 검정은 하지 않았다.",
            "",
            *table(
                [
                    "항",
                    "순위",
                    "제외",
                    "투입",
                    "발견 목록",
                    "고정 평균",
                    "원문",
                    "바꿔쓰기",
                    "영어",
                ]
            ),
        ]
    )
    for key in sorted(entries, key=lambda k: (-len({e.stem for e in training[k]}), k))[
        :10
    ]:
        slot, a, b = key
        term, rank = slot.split(".")
        row = []
        for lang in r.LANG:
            vals = [
                e.forward
                for e in events
                if e.key == key and e.language == lang and e.stem >= SPLIT
            ]
            row.append(
                str(len(vals)) + " / " + show(sum(vals) / len(vals) if vals else None)
            )
        append(
            out,
            term,
            int(rank) + 1,
            a,
            b,
            len({e.stem for e in training[key]}),
            show(entries[key]),
            *row,
        )
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    doc = json.loads((p.ROOT / "pivot-routeatom.json").read_bytes())
    (p.ROOT / "PIVOT_ROUTEATOM_IDENTITY.md").write_text(tabulate(read(p.ROOT, doc)))
