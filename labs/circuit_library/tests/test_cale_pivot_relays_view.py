"""Check aggregate tables and the embedded selection against source counts."""

import json

import numpy as np
import pytest

from experiments.cale import pivot_relays_report as r
from experiments.cale import pivot_relays_view as v

p = r.p


def test_projection_index_and_button_labels():
    assert [v.subset(k) for k in (0, 1, 2, 3, 4, 8)] == [
        "원본",
        "59",
        "60",
        "59 + 60",
        "58·61",
        "62·63",
    ]
    assert len({v.subset(k) for k in range(16)}) == 16
    a = np.full((2, len(p.ARMS), 192, 2, 2, 13), 0.0)
    a[..., 0] = a[..., 5] = 8
    a[..., 6] = a[..., 8] = 1
    for i in range(len(p.ARMS)):
        a[:, i, ..., 9] = np.array([i, i + 2])[:, None, None, None]
        a[:, i, ..., 1] = np.array([i, i + 1])[:, None, None, None]
    c = r.cell(a, np.tile([2.0, 1.0, 1.0], (2, 192, 2, 2, 1)), np.ones((8, 192)))
    d = {"cells": [c] * 8, "tests": 3888}
    assert "59 + 60" in v.tables(d)
    page = v.view(p.ROOT, d)
    assert "@@DATA@@" not in page and "https://" not in page
    data = json.loads(page.split("const {data,names}=")[1].split(";")[0])["data"]
    assert len(data) == 16
    for j, key in enumerate((*p.ARMS, "~m3", "donor")):
        for s in (0, 1):
            q = c["sides"][s]["metrics"]["U-C"]["word"]["values"]
            assert data[s]["scores"]["U-C"]["word"]["r"][j] == q[key]


def test_saved_aggregates_match():
    root = p.ROOT
    if not (root / "pivot-relays.json").exists():
        pytest.skip("requires generated results")
    d = json.loads((root / "pivot-relays.json").read_bytes())
    assert v.tables(d) == (root / "PIVOT_RELAYS_TABLES.md").read_text()
    assert v.view(root, d) == (root / "pivot-relays.html").read_text()
