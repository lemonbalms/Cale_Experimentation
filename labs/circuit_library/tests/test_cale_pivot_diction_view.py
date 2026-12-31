"""Check the offline reader independently of private score availability."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.cale import pivot_diction as p
from experiments.cale import pivot_diction_report as r
from experiments.cale import pivot_diction_view as view


def synthetic(monkeypatch):
    part = SimpleNamespace(
        part=0,
        indices=lambda i: (0, 0, 0, 0),
        words=lambda i: [("ABCDEF", "FBCDEA")] * 96,
        rival=lambda i: [("F", "A")] * 96,
        position=lambda i: 0,
    )
    jobs = []
    rng = np.random.default_rng(699)
    for _ in range(3):
        y = {k: np.tile([3, 1, 32, 33, 3, 2, 0, 0], (64, 1)) for k in p.NAMES}
        for v in list(y.values())[1:]:
            v[:, 1] -= rng.integers(0, 6, size=64)
        y["home.opposite"][0] = [1, 1, 33, 32, 2, 1, 0, 0]
        runner = np.full((len(y), 64), 2)
        row = {
            "post": rng.normal(size=(len(y), 64)),
            "live": y,
            "fixed": y,
            "liveRunner": runner,
            "fixedRunner": runner,
            "liveTied": [False] * 64,
            "fixedTied": [False] * 64,
        }
        jobs.append([row] * 4)
    one, data = r.cell(jobs, part, 0, 0, [{"ok": True}] * 8)
    parts = []
    for j in range(2):
        spec = {"block": j, "pairs": 0}
        meta = {
            "spec": spec,
            "factors": 1,
            "projection": 2,
            "ranking": 3,
            "packs": 4,
            "hashes": {n: n + 6 * j for n in range(6)},
        }
        cols = [
            (dict(one, block=b, panel=c, cue=q, context=j), data)
            for b in range(2)
            for c in range(3)
            for q in range(2)
        ]
        parts.append((meta, np.zeros((36, 12, 2, 2, len(p.WATCH))), cols))
    monkeypatch.setattr(p, "DRAWS", 24)
    return r.summarize(parts)


def test_full_report_contract_and_mismatched_site_counts(monkeypatch):
    doc = synthetic(monkeypatch)
    assert doc["primary"]["live"]["lost"] == 96
    assert doc["primary"]["common"] == 16 * 192
    packed = view.prepare(doc)
    assert len(packed["items"]) == 24 and packed["n"] == 4608
    assert view.render(packed).count("</script>") == 1
    doc["rows"][0]["orders"][0]["events"][0]["live"]["late.won"] += 1
    with pytest.raises(ValueError, match="rescues"):
        view.prepare(doc)


def test_measurement_and_html_match():
    f = p.ROOT / "pivot-diction.json"
    if not f.exists():
        pytest.skip("requires private report")
    assert (
        view.render(view.prepare(json.loads(f.read_bytes())))
        == f.with_suffix(".html").read_text()
    )
