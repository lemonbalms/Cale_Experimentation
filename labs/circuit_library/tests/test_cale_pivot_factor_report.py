"""Independent first-token and truth-table checks on each released intervention."""

from collections import Counter

import pytest

from experiments.cale import pivot_factor_report as report

p = report.p


def records():
    result = {}
    for job in range(3):
        chunk = p.preflight.read(p.ROOT / "pivot-269" / f"factor-{job}.json")
        for word, record in zip(chunk["words"], chunk["scores"], strict=True):
            assert word not in result
            result[word] = record
    assert len(result) == 192
    return result


def test_rebuild_factor_report_and_reject_damaged_replay():
    assert report.main() == p.preflight.read(p.ROOT / "pivot-factor.json")
    rec = next(iter(records().values()))
    rec["letters"][2 * p.I["cut.all.F"] + 1][0] += 1
    with pytest.raises(ValueError, match="restoration"):
        report.rr.validate(rec, p.ARMS, p.REPLAYS)


def test_count_directions_and_interactions_without_report_decoder():
    data = records()
    ref = p.preflight.read(p.ROOT / "pivot-factor.json")
    for cohort, items in zip(p.GROUPS, p.panels(), strict=True):
        z = ref["cohorts"][cohort]
        for t in range(2):
            wins = {}
            swings = {}
            for j, name in enumerate(p.ARMS):
                k = 2 * j + t
                wins[name] = []
                swings[name] = []
                for word in items:
                    r = data[word]
                    src = ord(word[3 * t]) - 65
                    dst = ord(word[3 - 3 * t]) - 65
                    a, b = r["values"][k]
                    wins[name].append(int(r["top"][k][0] == dst + 32 and a > b))
                    swings[name].append(r["letters"][k][dst] - r["letters"][k][src])
                assert sum(wins[name]) == z["scores"][name]["other"][t]
            for site in ("tail", "seps", "letters", "all"):
                for bg, names in [
                    (
                        "add",
                        ("post19", f"add.{site}.L", f"add.{site}.F", f"add.{site}.LF"),
                    ),
                    (
                        "cut",
                        (f"cut.{site}.LF", f"cut.{site}.F", f"cut.{site}.L", "post27"),
                    ),
                ]:
                    tab = z["factors"][site][bg]
                    counts = Counter(
                        "".join(map(str, row))
                        for row in zip(*(wins[n] for n in names), strict=True)
                    )
                    assert sum(counts.values()) == 96
                    assert {k: v[t] for k, v in tab["patterns"].items()} == {
                        f"{i:04b}": counts[f"{i:04b}"] for i in range(16)
                    }
                    for field, values in [("wins", wins), ("swing.margin", swings)]:
                        a, b, c, d = (sum(values[n]) for n in names)
                        assert (d - c - b + a) / 96 == pytest.approx(
                            tab[field]["interaction"][t]
                        )
