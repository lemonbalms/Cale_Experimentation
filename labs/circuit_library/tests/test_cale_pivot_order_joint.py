import pytest

from experiments.cale import pivot_order_joint as j


def test_pair_changes_require_exact_token_identity():
    record = {"values": [[3, 3]], "top": [[50, 51]]}
    assert j.winner(record, "clean", 0, 0) == -1
    record["values"] = [[2, 3]]
    with pytest.raises(ValueError, match="invalid top"):
        j.winner(record, "clean", 0, 0)


def test_joint_transfers_require_the_same_pair_under_both_layouts():
    result = j.main()
    for t, expected in enumerate(((113, 136, 99), (63, 80, 55))):
        rows = [panel[f"{role}.{t}"] for panel in result.values() for role in range(2)]
        assert (
            tuple(
                sum(r[k] if k != "both" else len(r[k]) for r in rows)
                for k in ("ends", "middle", "both")
            )
            == expected
        )
        assert all(set(r["both"]).isdisjoint(r["same_source_changed"]) for r in rows)
    assert 4 in result["322"]["0.0"]["both"]
