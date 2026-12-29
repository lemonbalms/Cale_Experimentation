"""Recompute every decision, crossing curve and rendered value from the raw scores."""

import pytest

from experiments.cale import limb_figure, limb_report, limb_trace
from experiments.cale import limb_plan as p


def test_new_cohorts_and_exploratory_repeats_stay_separate():
    audit = limb_report.main(p.ROOT)
    assert audit == p.preflight.read(p.ROOT / "limb-report.json")
    trace = limb_trace.main(p.ROOT)
    assert trace == p.preflight.read(p.ROOT / "limb-trace.json")
    assert len(trace["hashes"]) == 6 and len(audit["hashes"]) == 12
    edits, _ = limb_report.data.load(p.ROOT, "edit")
    for g, seeds in p.COHORTS.items():
        group = audit["groups"][g]
        assert group["patterns"]["all"]["n"] == 96
        subset = limb_report.data.group(edits, g)
        _, y, z = subset
        native = limb_report.describe({k: z[k][:24] for k in ("l", "u1")}, y[:24])
        sweep = trace["groups"][limb_trace.PANELS[seeds[0]]]
        for k in native:
            assert sweep[k]["new"] == native[k]["new"]
            assert sweep[k]["margin"] == native[k]["new_margin"]
        assert sweep["after.39"] == sweep["l"] and sweep["until.39"] == sweep["u1"]
    assert limb_figure.render(p.ROOT) == (p.ROOT / "limb.html").read_text()


@pytest.mark.parametrize(
    ("field", "error"),
    [
        ("undo.u1", "restore"),
        ("skip.39", "terminal checks"),
        ("only.25", "terminal checks"),
    ],
)
def test_corrupt_crossing_or_undo_is_detected(monkeypatch, field, error):
    read = p.preflight.read

    def corrupt(path):
        item = read(path)
        if path.name == "trace-0.json":
            item["scores"][0][field][0] += 1
        return item

    monkeypatch.setattr(p.preflight, "read", corrupt)
    with pytest.raises(ValueError, match=error):
        limb_trace.inspect(280439, p.ROOT)


def test_changed_reference_shard_invalidates_sweep(monkeypatch):
    read = p.preflight.read

    def corrupt(path):
        item = read(path)
        if path.name == "edit-0.json":
            item["results"][0]["scores"]["u1"][1] += 1
        return item

    monkeypatch.setattr(p.preflight, "read", corrupt)
    with pytest.raises(ValueError, match="identity"):
        limb_trace.inspect(280442, p.ROOT)
