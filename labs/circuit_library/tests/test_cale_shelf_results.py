"""Independent counts from raw outputs with no sign-test or grade helper."""

from collections import Counter

from experiments.cale import shelf_report as gr

p = gr.p


def test_each_nominal_condition_is_independently_recounted():
    result = p.preflight.read(p.ROOT / "shelf-report.json")
    assert result["kit"] == p.KIT and result == gr.main(p.ROOT)
    cases = p.panel()
    scores = {tag: {} for tag in gr.ARMS}
    for relative in result["hashes"]:
        obj = p.preflight.read(p.ROOT / relative)
        assert obj["layers_recovered"] == 40
        for tag, table in obj["scores"].items():
            assert set(table).isdisjoint(scores[tag])
            scores[tag].update(table)
    assert scores["reload"] == scores["clean"]
    for tag, table in scores.items():
        assert len(table) == 2880
        tally = Counter()
        for i, r in enumerate(cases):
            a, y, n = [table[str(3 * i + j)] for j in range(3)]
            g = r["group"]
            gold = r["gold"]
            tally[g, "choice"] += int(
                all(a[gold] > a[j] for j in range(4) if j != gold)
            )
            tally[g, "verify"] += int(y[4] + n[5] > y[5] + n[4])
            tally[g, "both"] += int(y[4] > y[5] and n[5] > n[4])
        for (g, m), v in tally.items():
            assert v == result["domains"][g]["arms"][tag][m]["wins"]


def test_no_ten_way_claim_is_inferred_from_a_single_task():
    result = p.preflight.read(p.ROOT / "shelf-report.json")
    seen = 0
    for name, report in result["domains"].items():
        for candidate, formats in report["tests"].items():
            for metric, score in formats.items():
                ok = min(report["arms"]["clean"][metric]["halves"]) >= 29
                for v in score["contrasts"].values():
                    seen += 1
                    ok = (
                        ok
                        and v["one_sided"] < 0.025 / 180
                        and all(n > 0 for n in v["halves"] + v["gap_halves"])
                    )
                assert (
                    ok
                    == score["signal"]
                    == (name in result["signals"][candidate][metric])
                )
    assert seen == 180
