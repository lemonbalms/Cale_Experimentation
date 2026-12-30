"""Reproduce descriptive stem co-occurrence and inspect the loss cases."""

import json
from collections import Counter

import pytest

from experiments.cale import pivot_juniper as p

pytestmark = pytest.mark.skipif(
    not (p.ROOT / "pivot-juniper.json").exists()
    and not any((p.ROOT / "pivot-465").glob("juniper-*.json")),
    reason="Run the local Qwen4 protocol to generate measurements",
)


def test_shared_pair_direction_per_stem():
    report = json.loads((p.ROOT / "pivot-juniper.json").read_bytes())
    sets = report["selection"]["sets"]
    assert (
        sets["first"] == [58] and sets["last"] == [82] and sets["overlap"] == [58, 82]
    )
    result = {arm: Counter() for arm in report["posthoc"]}
    for worker in range(3):
        rows = json.loads((p.ROOT / f"pivot-465/juniper-{worker}.json").read_bytes())[
            "rows"
        ]
        for j, pair in enumerate(p.pairs()[96 + worker : 192 : 3]):
            col = 2 * j + int(pair[1].endswith("C"))
            for arm, counts in result.items():
                k, path = arm.split(".")
                votes = Counter()
                for i in range(8, 16):
                    grid = rows[i]["channels"][path][k]["scores"]
                    diff = {
                        name: values[col][0] - values[col][1]
                        for name, values in grid.items()
                    }
                    for q in sets:
                        for a, b in ((q + ".open", "native"), ("product", q + ".omit")):
                            votes[q] += int(
                                diff[a] > diff[b] if i % 2 == 0 else diff[a] < diff[b]
                            )
                counts.update(q for q, n in votes.items() if n == 16)
    for arm, counts in result.items():
        for q in sets:
            assert counts[q] == report["posthoc"][arm]["signed"][q]["all_16"]
    assert [result["pulse.both"][q] for q in ("first", "last", "overlap")] == [8, 0, 68]


def test_strict_rivals_are_separate_from_tied_losses():
    frames = json.loads((p.ROOT / "pivot-juniper.json").read_bytes())["order"]["frames"]

    def lost(k):
        return [
            v
            for name, f in frames.items()
            if name.endswith("last." + k)
            for v in f["XC"]["protected"]["events"]
            if v["before"] > 0
        ]

    assert [
        (x["word"], x["before"], x["after"], x["winner"]) for x in lost(p.NATIVE)
    ] == [("LNIDQC", 0.75, 0.0, -1)]
    failures = lost("pulse")
    assert len({x["word"] for x in failures}) == 39
    assert len(failures) == 50
    assert sum(x["winner"] == 32 for x in failures) == 39
    assert sum(x["winner"] == -1 for x in failures) == 4
    assert sum(x["winner"] == ord(x["word"][-2]) - 33 for x in failures) == 7
    assert sum(x["penultimate_rival"] for x in failures) == 8
