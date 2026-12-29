"""Reconstruct prompt pairs and count strict wins without using the margin scorer."""

from experiments.cale import pivot_gate as g
from experiments.cale import pivot_report as r


def test_public_records_match_original_shards():
    assert r.main() == r.preflight.read(g.p.ROOT / "pivot-report.json")
    assert g.main() == g.preflight.read(g.p.ROOT / "pivot-native.json")


def test_all_winners_including_ignored_cue_and_missing_letters():
    raw, _ = g.verify(g.p.ROOT)
    score = g.main()
    for part, group in enumerate(g.p.GROUPS):
        counts = [0] * 8
        missing_ab = 0
        for shard in raw:
            for w, rec in list(zip(shard["items"], shard["scores"], strict=True))[
                part * 32 : (part + 1) * 32
            ]:
                for i, ((best, _), (a, b)) in enumerate(
                    zip(rec["top"], rec["values"], strict=True)
                ):
                    chosen = chr(33 + best) if 32 <= best < 58 else None
                    expected = w[-1 if i in (1, 3, 5) else 0]
                    counts[i] += int(a > b and chosen == expected)
                    missing_ab += int(
                        i < 2 and a > b and chosen in ("A", "B") and chosen not in w
                    )
        assert counts == [
            side["wins"]
            for task in g.p.p.NAMES
            for side in score["groups"][group][task]["sides"]
        ]
        assert missing_ab == (50, 0)[part]
    assert {k for k, v in score["eligible"].items() if v} == {"ko"}
