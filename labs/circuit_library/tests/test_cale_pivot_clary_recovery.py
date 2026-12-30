import pytest

from experiments.cale import pivot_clary_recovery as r


def test_same_total_can_hide_recovery_and_new_damage():
    def row(x, y):
        return [
            x,
            y,
            0,
            0,
            0,
            0,
            0,
            0,
            7,
            1 if x > y else 2,
            2 if x > y else 1,
            max(x, y),
            min(x, y),
        ]

    good, bad, tie = row(3, 1), row(0, 1), row(1, 1)

    def item(a, b, c):
        return (1, a, {"1111": b, "0111": c})

    d = r.compare(
        [
            item(good, bad, good),
            item(good, good, bad),
            item(good, tie, tie),
            item(bad, good, bad),
            item(bad, bad, good),
        ]
    )
    assert d["counts"]["opposite"] == d["counts"]["tie"] == d["stems_with_losses"] == 1
    assert d["by_key"]["0111"] == {
        "wins": 2,
        "regained": 1,
        "lost_again": 1,
        "new_loss": 1,
        "other_gain": 1,
        "other_loss": 1,
    }
    assert d["counts"]["total"] == 2
    assert d["native_margin_median"] == {"lost": 2, "retained": 2}


@pytest.mark.skipif(
    not (r.p.ROOT / "pivot-clary.json").exists(), reason="requires private scores"
)
def test_matched_counts_include_both_endpoints_and_panels():
    out = r.report()
    for label, n in out["all"]["counts"].items():
        for a, b in (("B", "X"), ("panel1", "panel2")):
            assert n == sum(out[k]["counts"].get(label, 0) for k in (a, b))
    assert out["all"]["by_key"]["1111"]["regained"] == 0
