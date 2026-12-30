import json

import pytest

from experiments.cale import pivot_ledger_report as r


def test_all_sites_use_all_discovery_panels():
    saved = json.loads((r.p.ROOT / "pivot-ledger.json").read_text())
    assert r.main() == saved
    assert saved["order"] == ["JL.last", "JL.paraphrase", "JM.last", "JM.paraphrase"]
    positions = list(saved["writes"])
    assert tuple(positions) == r.p.WRITES
    assert saved["selection"] == max(
        positions, key=lambda k: min(saved["writes"][k]["ratios"])
    )
    for k in positions:
        assert saved["writes"][k]["min"] == min(saved["writes"][k]["ratios"])


def test_reject_nonphysical_or_unpaired_gate_data():
    source = {"movement": {"clean": [[4, 0, 0]] * 64}}
    row = {
        "energy": [4] * 64,
        "signed": [[6] * 64] * 80,
        "changed": [[9] * 64] * 80,
        "step": [[0.25] * 64] * 80,
    }
    r.validate(row, source)
    with pytest.raises(ValueError, match="identity"):
        r.validate(dict(row, signed=[[3] * 64] * 80), source)
    with pytest.raises(ValueError, match="energy"):
        r.validate(dict(row, energy=[0] * 64), source)
