"""Descriptive follow-up to 706, using four non-overlapping native cohorts."""

import hashlib
import json
from collections import defaultdict

from experiments.cale import full
from experiments.cale import pivot_crossroads as crossroads
from experiments.cale import pivot_funnel as funnel
from experiments.cale import pivot_last_reads as p
from experiments.cale import pivot_sluice as sluice
from experiments.cale.causal_stats import check

# Use only the new 32 rows for each cohort, never 720's additional replay rows.
COHORTS = (
    (713, crossroads, "crossroads", {"J": "late.source"}),
    (720, funnel, "funnel", {"J": "late.source"}),
    (726, sluice, "sluice", {"J": "joint", "F": "first", "S": "second", "T": "mix12"}),
    (
        732,
        p,
        "last-reads",
        {"J": "joint", "F": "first", "S": "second", "T": "T", "ST": "ST"},
    ),
)


def external(word, record):
    # Only a unique winner can count as an out-of-list answer.
    if record[5] == record[6]:
        return "tie"
    token = record[3]
    check(record[5] > record[6] and int(token) == token, "ranking")
    if any(ord(c) - 33 == token for c in word):
        return "inside"
    return chr(int(token) + 33) if 32 <= token <= 57 else "other"


def totals(records):
    def outside(k):
        return k not in ("inside", "tie")

    u = {i for i, (_, _, n, _) in enumerate(records) if n == "U"}
    after = {i for i, (_, _, _, d) in enumerate(records) if d == "U"}
    return [
        len(records),
        sum(n == "tie" for _, _, n, _ in records),
        sum(outside(n) for _, _, n, _ in records),
        sum(outside(d) for _, _, _, d in records),
        sum("U" not in w for _, w, _, _ in records),
        len(u),
        len({records[i][0] for i in u}),
        len(u & after),
        len(after - u),
        sum("C" not in w for _, w, _, _ in records),
        sum(n == "C" for _, _, n, _ in records),
        sum(d == "C" for _, _, _, d in records),
    ]


def scan(root, num, module, name, arms):
    manifest = json.loads((root / f"pivot-{name}.json").read_bytes())
    check(
        manifest["arms"] == list(module.ARMS) and manifest["spec"] == module.spec(),
        "plan",
    )
    panel = module.Panel(0)
    groups = defaultdict(list)
    vocabulary = set()
    for job in range(3):
        raw = (root / f"pivot-{num}/chain-{job}.json").read_bytes()
        check(hashlib.sha256(raw).hexdigest() == manifest["sources"][job], "source")
        data = json.loads(raw)
        check(
            data["job"] == job
            and data["spec"] == manifest["spec"]
            and data["tokens"] == manifest["tokens"][job],
            "job",
        )
        for idx, (ctx, row) in enumerate(module.ROWS):
            blk, _, wording, q = panel.indices(row)
            ws = panel.words(row)[job::3]
            source = data["rows"][idx]
            for j, (word, ids) in enumerate(
                zip((w for pair in ws for w in pair), source["ids"], strict=True)
            ):
                stem = blk * 96 + 3 * (j // 2) + job
                check(ids[0] == ord(word[5 * q]) - 33, "target")
                vocabulary.add(frozenset(word))
                n = external(word, source["scores"][0][j])
                for label, k in arms.items():
                    d = external(word, source["scores"][module.ARMS.index(k)][j])
                    groups[ctx, wording, q, label].append((stem, word, n, d))
    check(
        len(groups) == 8 * len(arms)
        and all(len(v) == 768 for v in groups.values())
        and len(vocabulary) == 384,
        "coverage",
    )
    return groups, vocabulary


def line(*row):
    return "| " + " | ".join(map(str, row)) + " |"


def table(root):
    text = [
        "# 목록에 없는 1위 응답의 반복 여부",
        "",
        "[이번 실험](PIVOT_LAST_READS.md) · [첫 관찰](PIVOT_NEIGHBOR.md) · [검산 코드](pivot_last_reads_outside.py)",
        "",
        "정답과 달라도 제시한 여섯 글자 중 하나를 고른 경우에는 목록 밖으로 세지 않았다. 단독 1위만 세고 원본의 공동 1위를 별도로 표시했다. 모든 질문에 uppercase가 들어 있다. U나 C가 포함된 목록은 해당 글자가 목록 밖의 답이 될 수 없다.",
        "",
        "각 행의 분모는 원본과 해당 개입을 짝지은 입력 768개다. ‘세트’는 U를 잘못 고른 서로 다른 원본 세트 수다. ‘유지’와 ‘신규’는 개입 뒤에도 남은 U 오류와 새로 생긴 U 오류다. 동일한 원본이 여러 개입에서 반복되므로 개입 간 수치를 더하지 않는다.",
        "",
        "N은 원본, J는 58·61번, F는 58번, S는 61번 교체다. T는 35층의 58번 키와 값만 바꾸고 60번 7번 헤드 출력을 전달했다. ST는 S에 T를 함께 적용했다. 720번의 과거 재실행은 제외했다. 이 표는 탐색용이며 31번 단어의 인과 효과를 검증하지 않는다.",
        "",
        line(
            "실험",
            "문맥",
            "표현",
            "질문",
            "개입",
            "입력",
            "N 동점",
            "N 밖",
            "개입 밖",
            "U 없음",
            "N U",
            "세트",
            "유지",
            "신규",
            "C 없음",
            "N C",
            "개입 C",
        ),
        line(*(["---"] * 5 + ["---:"] * 12)),
    ]
    seen = set()
    for spec in COHORTS:
        groups, vocab = scan(root, *spec)
        check(vocab.isdisjoint(seen), "reused list")
        seen.update(vocab)
        for (ctx, w, q, arm), values in sorted(groups.items()):
            text.append(
                line(
                    spec[0],
                    ctx + 1,
                    ("list", "sequence")[w],
                    ("첫", "끝")[q],
                    arm,
                    *totals(values),
                )
            )
    return "\n".join(text) + "\n"


if __name__ == "__main__":
    full.atomic(p.ROOT / "PIVOT_LAST_READS_OUTSIDE.md", table(p.ROOT))
