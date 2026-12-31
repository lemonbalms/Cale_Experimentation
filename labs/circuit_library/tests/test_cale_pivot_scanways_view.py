"""Ensure the offline display always uses the natural target and exact mask order."""

import json

import numpy as np
import pytest

from experiments.cale import pivot_scanways_report as r
from experiments.cale import pivot_scanways_tables as t
from experiments.cale import pivot_scanways_view as view


def toy():
    score = np.zeros((132, 192, 2, 2, 2, 2, 11))
    score[..., 3] = 36
    score[..., 5] = score[..., 0] = 6
    score[..., 6] = score[..., 8] = 1
    score[2:4, ..., 0] = score[2:4, ..., 5] = 8
    for bg in ("n", "f"):
        for k in range(64):
            i = r.p.ARMS.index(r.p.label(bg, k))
            score[i, ..., 0] = score[i, ..., 5] = 6 + k / 32
    part = r.analyze(score, np.ones((3, 192)))
    return {
        "parts": [part, part],
        "common": {k: [] for k in r.TARGETS},
        "taps": [[[2, 0, 1]] * 2] * 3,
        "tests": 3648,
    }


def test_view_data_matches_mask_numbering():
    d = toy()
    text = view.create(r.p.ROOT, d)
    assert "@@DATA@@" not in text and "https://" not in text
    data = json.loads(text.split("const {data,common}=")[1].split(";")[0])["data"]
    assert (
        len(data) == 8 and t.flag(60) == "– · 둘 · 둘" and t.flag(21) == "끝 · 끝 · 끝"
    )
    for row in data:
        assert len(row["scores"]) == 64
        for i, a in enumerate(row["scores"]):
            assert a[0] == 1 - (1 - i / 64) ** 2
    assert t.rows(d).count("| 63 | 둘 · 둘 · 둘 |") == 4


def test_generated_tables_and_display():
    root = r.p.ROOT
    if not (root / "pivot-scanways.json").exists():
        pytest.skip("requires local scores")
    d = json.loads((root / "pivot-scanways.json").read_bytes())
    assert t.rows(d) == (root / "PIVOT_SCANWAYS_TABLES.md").read_text()
    assert view.create(root, d) == (root / "pivot-scanways.html").read_text()
