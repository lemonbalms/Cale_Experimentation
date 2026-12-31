"""Render the control panel from synthetic counts or validated experiment files."""

import json

import pytest

from experiments.cale import pivot_waypoint as p
from experiments.cale import pivot_waypoint_data as data
from experiments.cale import pivot_waypoint_view as v


def sample(n):
    def events(names):
        return {
            k: {"won": n * 380, "n": n * 384, "lost": 0, "gained": 0, "endShift": 0}
            for k in names
        }

    row = {
        "pairs": n * 192,
        "common": n * 190,
        "valid": n,
        "cells": n,
        "direct": events(data.LABELS),
        "live": events(p.ARMS),
    }
    for j, k in enumerate(p.OUTCOMES):
        ci = {
            term: [-1.2, (-1 if j == 1 else 1) * (i % 8) * 0.39, 3.2]
            for i, term in enumerate(p.KEYS)
        }
        for name, mean in zip(p.KEYS[:3], (1, 1, 2), strict=True):
            ci[name] = [mean - 0.1, mean, mean + 0.1]
        row[k] = {
            "ci": ci,
            "original": [0.5, -0.5],
            "passed": {"24.late.controls": n},
            "split": {},
        }
    return row


def example():
    return {
        "directions": p.TAILS,
        "rows": [{}] * 24,
        "primary": sample(16),
        "backgrounds": [sample(8) for _ in range(2)],
        "panels": [sample(8) for _ in range(3)],
    }


def test_counts_must_balance_on_the_same_set():
    d = example()
    html = v.render(v.prepare(d))
    assert "__DATA__" not in html and "https://" not in html
    d["primary"]["live"]["away"]["lost"] = 7
    with pytest.raises(ValueError, match="winner"):
        v.prepare(d)


def test_does_not_allow_inconsistent_margin():
    d = example()
    d["backgrounds"][0]["end"]["ci"]["total"][1] = 0
    with pytest.raises(ValueError, match="contrast"):
        v.prepare(d)


def test_screen_matches_final_scores():
    path = p.ROOT / "pivot-waypoint.json"
    if not path.exists():
        pytest.skip("no private replay")
    assert (
        v.render(v.prepare(json.loads(path.read_bytes())))
        == (p.ROOT / "pivot-waypoint.html").read_text()
    )
