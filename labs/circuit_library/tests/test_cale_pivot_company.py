"""Verify row permutations, recorded task assignments and repair results."""

import json
from copy import deepcopy

import pytest

from experiments.cale import pivot_company as p
from experiments.cale import pivot_company_report as r


def test_replay_all_strict_errors_and_trace_both_reversals():
    result = r.main()
    assert result == json.loads((p.ROOT / "pivot-company.json").read_text())
    rows = result["cases"]
    assert len({x["word"] for x in rows}) == len(rows) == 62
    assert [v["correct"]["company"] for v in result["cohorts"].values()] == [25, 23]
    assert result["total"]["changed_winner"] == {
        "screen": 0,
        "move": 0,
        "company": 48,
        "repair": 0,
    }
    assert result["total"]["moved_rows_exact"] == 62 * 64
    for row in rows:
        assert row["replayed_batch"] and row["move_trace_equal"]
        assert row["company_matches_challenge"] and not row["company_matches_original"]
        assert row["first_routed_layer"] == 0 and row["repair_first_matches"]
        assert row["repair_scores_equal"] and row["repair_path_equal"]
        assert row["patches"] == list(range(40))
        values = row["arms"]
        assert values["screen"]["lead"] < 0
        assert values["move"] == values["repair"] == values["screen"]
    assert (
        next(x for x in rows if x["word"] == "PILVA")["arms"]["company"]["lead"]
        == 8.875
    )


def test_scores_at_each_slot_are_rolled_together():
    for job in range(3):
        batch = json.loads((p.ROOT / f"pivot-372/company-{job}.json").read_text())
        for item in batch["items"]:
            original, shifted, _, patched = item["scores"]
            for key in ("letters", "values", "top"):
                col = original[key]
                assert shifted[key] == col[-17:] + col[:-17]
                assert patched[key] == col[item["meta"]["slot"]]
            assert item["first"][1] == {}
            assert item["first"][2]["routed"][0] == 0
            for key in ("ids", "weights", "input", "incoming", "after_attention"):
                assert item["first"][2][key][0] == 1
                assert key not in item["first"][3]


def test_invalid_trace_or_reassigned_target_rejected_and_real_drift_reported():
    item = json.loads((p.ROOT / "pivot-372/company-0.json").read_text())["items"][0]
    original, _, new, _ = item["scores"]
    meta = item["meta"]
    natural = {k: [v] * 64 for k, v in new.items()}
    with pytest.raises(ValueError, match="assignment"):
        r.audit(item, meta | {"slot": (meta["slot"] + 1) % 64}, original, natural)
    for update, reason in [
        ({"patches": [0, 1, 1]}, "patch layers"),
        ({"incoming": [2, 1, 1.0, 0]}, "residual continuity"),
        ({"routed": [0, 1, 1.0, 64]}, "trace difference"),
    ]:
        bad = deepcopy(item)
        bad["first"][3].update(update)
        with pytest.raises(ValueError, match=reason):
            r.audit(bad, meta, original, natural)
    bad = deepcopy(item)
    bad["scores"][3] = new
    assert not r.audit(bad, meta, original, natural)["repair_scores_equal"]
    bad["first"][2]["weights"][0] = 0
    assert r.audit(bad, meta, original, natural)["first_routed_layer"] is None
