"""Never substitute small numeric error for an exact reconstruction."""

import pytest

from experiments.cale import pivot_teak_precision as q


def test_one_bit_disagreement_changes_exact_row_count():
    sample = {"rows": 64, "exact": 64, "relative": 0.0, "worst": 0.0, "maxAbs": 0.0}
    overall = {**sample, "rows": 512, "exact": 512}
    doc = {
        k: "0" * 64
        for k in ("reference", "source", "features", "result", "tokens", "weights")
    }
    doc.update(
        plan=q.PLAN,
        frames={str(i): {k: sample.copy() for k in q.KEYS} for i in q.FRAMES},
        all={k: overall.copy() for k in q.KEYS},
    )
    q.validate(doc)
    changed = {"exact": 63, "relative": 1e-7, "worst": 1e-6, "maxAbs": 1e-5}
    doc["frames"]["8"]["output"].update(changed)
    with pytest.raises(ValueError, match="frame summary"):
        q.validate(doc)
    doc["all"]["output"].update({**changed, "exact": 511})
    q.validate(doc)
    total = q.combine([doc["all"]["output"], overall, overall])
    assert total["exact"] == 1535 and total["rows"] == 1536


def test_grid_rejects_different_features_even_with_matching_statistics(monkeypatch):
    monkeypatch.setattr(q, "validate", lambda _: None)
    base = {
        k: "same"
        for k in (
            "source",
            "tokens",
            "weights",
            "features",
            "reference",
            "ids",
            "job",
            "plan",
        )
    }
    base["device"] = "cuda"
    doc = {k: {**base, "device": "grid-" + k} for k in q.GRIDS}
    q.verify_grid(doc, base)
    doc["front"]["features"] = "other"
    with pytest.raises(ValueError, match="diagnostic source"):
        q.verify_grid(doc, base)
