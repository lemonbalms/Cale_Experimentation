from experiments.cale import pivot_dose as d


def test_monotonicity_by_original_order_and_fixed_row_ids():
    p = d.p
    r = p.preflight.read(p.ROOT / "pivot-dose.json")
    assert r == d.main()
    raw = [
        p.preflight.read(p.ROOT / "pivot-280" / f"message-{j}.json") for j in range(3)
    ]
    for i, w in enumerate(p.panels()):
        for j, l in enumerate("AB"):
            for t in (0, 1):
                row = r["rows"][str(280 + i)][l][t]
                lost = []
                count = 0
                for n, word in enumerate(w):
                    rec = raw[n % 3]["scores"][i * 64 + j * 32 + n // 3]
                    target = ord(word[3 * (1 - t)]) - 33
                    bits = []
                    gaps = []
                    for k in (5, 16, 12, 17, 18):
                        u = 2 * k + t
                        ok = rec["top"][u][0] == target
                        a, b = rec["values"][u]
                        bits.append(ok and a > b)
                        gaps.append(rec["letters"][u][target - 32] - (b if ok else a))
                    if sorted(bits) != bits:
                        lost.append(n + 1)
                    count += gaps == sorted(gaps)
                assert row["reversals_one_based"] == lost
                assert row["nondecreasing_gap"] == count
                assert row["no_strict_reversal"] == 96 - len(lost)
                assert (
                    row["different_parallel_vs_unit"]
                    == row["larger_coefficient_wins"] + row["smaller_coefficient_wins"]
                )
