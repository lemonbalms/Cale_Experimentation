"""Validate aggregate references and readout panels without disclosing item traces."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.cale import pivot_concord_view as view


def test_sample_numbers_and_signed_contrast_follow_both_blocks(monkeypatch):
    state = np.zeros((24, 2, 96, 5, 26))
    for i in range(24):
        for z in range(2):
            state[i, z, :, :, 0 if i % 2 == z else 1] = 1
    monkeypatch.setattr(view.decoder, "grid", lambda _: state)
    monkeypatch.setattr(view.p, "words", lambda i: [("AXYZWB", "BXYZWA")] * 96)
    docs = view.examples({})
    for v in docs:
        assert v["single"] == [1536] * 3 and v["paired"] == [384] * 3
        assert sorted(t["id"] for t in v["samples"]) == sorted(
            t + 1 for t in view.SAMPLES * 2
        )
        matrix = np.array(v["samples"][0]["scores"])
        assert np.allclose(
            matrix[4], (matrix[0] - matrix[1] - matrix[2] + matrix[3]) / 4
        )
    page = view.render({"label": "</script>"})
    assert "__DATA__" not in page and "\\u003c/script>" in page


def test_chart_rejects_inconsistent_inputs():
    with pytest.raises(ValueError, match="study"):
        view.audit({"tails": 0}, SimpleNamespace(TAILS=1), [])


@pytest.mark.skipif(
    not (view.p.ROOT / "pivot-concord.html").exists(), reason="private reports"
)
def test_offline_page_binds_to_live_and_fixed_summaries():
    assert (view.p.ROOT / "pivot-concord.html").read_text() == view.run()
    d = json.loads((view.p.ROOT / "pivot-parity.json").read_bytes())
    d["summary"][1]["fixed"]["seven"]["gates"]["matched"] += 1
    with pytest.raises(ValueError, match="replication"):
        view.audit(d, view.second, view.follow.GATES)
