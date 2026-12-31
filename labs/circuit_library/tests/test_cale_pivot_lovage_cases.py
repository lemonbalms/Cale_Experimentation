import pytest

from experiments.cale import pivot_lovage_cases as r


def test_one_stem_can_contribute_losses_in_both_strata():
    narrow = [3, 1, 1, 3, 33, 34, 3, 1]
    wide = [5, 1, 1, 5, 33, 34, 5, 1]
    miss = [1, 3, 3, 1, 34, 33, 3, 1]

    def sample(stem, x, y, z, count=1):
        return stem, x, count, {"d7": y, "d0": z}

    out = r.compare(
        [
            sample(0, narrow, miss, wide),
            sample(0, wide, miss, miss, 2),
            sample(1, wide, wide, miss),
            sample(1, miss, miss, narrow),
        ]
    )
    assert out["totals"] == {"inputs": 4, "wins": 3, "losses": 2}
    assert (
        out["stems"]["lost_narrow"]
        == out["stems"]["lost_wide"]
        == out["stems"]["any_loss"]
        == 1
    )
    assert out["stems"]["unique"] == out["stems"]["runner"] == 1
    assert out["transitions"]["d0"] == {
        "wins": 2,
        "regained": 1,
        "also_lost": 1,
        "new_loss": 1,
        "new_gain": 1,
        "same_top": 1,
    }


@pytest.mark.skipif(
    not (r.p.ROOT / "pivot-lovage.json").exists(), reason="requires private trial files"
)
def test_each_stem_belongs_to_only_one_panel():
    d = r.main()
    for c in "BX":
        for key, n in d[c]["stems"].items():
            assert n == d["1" + c]["stems"][key] + d["2" + c]["stems"][key]
