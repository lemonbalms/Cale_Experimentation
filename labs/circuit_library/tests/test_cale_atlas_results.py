"""Compare every new score and the linked checksums without model weights."""

import pytest

from experiments.cale import atlas_check, atlas_figure, atlas_report
from experiments.cale import atlas_plan as p


def test_public_scores_and_recipient_only_replay_are_reproducible():
    audit = atlas_report.main(p.ROOT)
    assert audit == p.preflight.read(p.ROOT / "atlas-report.json")
    replay = atlas_check.main(p.ROOT)
    assert replay == p.preflight.read(p.ROOT / "atlas-replay.json")
    for g, v in audit["groups"].items():
        assert replay["groups"][g]["l_replayed"] == 96
        for key, group in v.items():
            result = replay["groups"][g][key]
            assert result["with_l_new"] == group["counts"]["add"]["new"]
            assert result["n"] == group["joint"]["lists"]
    assert atlas_figure.render(p.ROOT) == (p.ROOT / "atlas.html").read_text()


def test_one_changed_score_invalidates_the_independent_check(monkeypatch):
    read = p.preflight.read

    def changed(path):
        row = read(path)
        if path.name == "replay-0.json":
            row["scores"][0]["direct.add"][0] += 1
        return row

    monkeypatch.setattr(p.preflight, "read", changed)
    with pytest.raises(ValueError, match="donor-free score mismatch"):
        atlas_check.main(p.ROOT)
