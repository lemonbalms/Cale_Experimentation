"""Test threshold failures, reciprocal winners and the complete replay."""

import json

import numpy as np
import pytest

from experiments.cale import pivot_last_reads_report as r

p = r.p


def test_mates_interchange_every_edge():
    assert len(r.MATES) == 86
    for k, (x, y) in p.ROUTES.items():
        assert r.MATES[r.MATES[k]] == k
        assert p.ROUTES[r.MATES[k]] == (63 - x, 63 - y)


def test_self_sufficient_and_redundant_route_are_distinct():
    a = np.ones((192, 2))
    tab = {
        **{"n." + k: a * (0.90 if x & 16 else 0.05) for k, (x, _) in p.ROUTES.items()},
        "native": 0 * a,
        "second": a,
        "n.m0": 0 * a,
        "n.m63": a,
    }

    def compare(eligible=True):
        return r.route(tab, "n", np.ones((2, 192)), eligible, True)

    s = compare()
    assert "m16" in s["passed"] and "m47" not in s["passed"]
    assert "direct" in s["passed"] and "relay" not in s["passed"]
    assert not compare(False)["passed"]
    tab["n.m47"] = a * 0.7
    assert compare()["failed"]["m16"] == ["closed"]
    tab["n.m0"] = a
    with pytest.raises(ValueError, match="both endpoints"):
        compare()


def test_restore_requires_closer_response_than_control_in_addition_to_travel():
    ones = np.ones(192)
    values = {k: ones for k in r.BASIS}
    errors = {
        k: ones
        for k in (
            "native",
            "H",
            "T",
            "Ju",
            "Jh",
            "sumJ",
            "sumH",
            "sumJLogit",
            "sumHLogit",
            *p.WEIGHTS,
        )
    }
    cut = {k: ones * v for k, v in zip(p.WEIGHTS, (0.1, 0.9, 0.81, 0.60), strict=True)}
    result = r.tests(values, cut, errors)
    assert (result["rescue"]["other"] > 0).all() and not result["rescue"][
        "otherError"
    ].any()
    assert (result["bank"]["half"] > 0).all()
    assert (result["sumJ"]["tenth"] < 0).all()


def test_match_both_winners_in_both_blocks_and_exclude_new_switches():
    def base():
        a = np.zeros((192, 2, 11))
        a[..., 3] = [32, 33]
        a[..., 5] = 1
        a[..., 7] = [0, 1]
        a[..., 8] = 1
        return a

    def flip(a, i):
        a[i] = a[i, ::-1].copy()

    n = base()
    j = base()
    flip(j, 0)
    flip(j, 110)
    tab = {"a": n, "b": j, "x": j.copy()}

    def again():
        aligned = {k: v[:, None, None, None] for k, v in tab.items()}
        return r.decisions(aligned, "a", "b", ("x",))["x"]

    assert again()["reproduced"]
    flip(tab["x"], 40)
    assert again()["new"] == 1 and not again()["reproduced"]
    flip(tab["x"], 40)
    tab["x"][0, 0, 3] = 34
    assert (
        again()["matched"] == 1 and again()["shared"] == 2 and not again()["reproduced"]
    )
    tab["x"] = j.copy()
    tab["x"][0, 0, 6] = 1
    assert not again()["reproduced"]
    flip(j, 0)
    tab["x"] = j.copy()
    assert not again()["reproduced"]


def test_replay_saved_sources(tmp_path):
    saved = p.ROOT / "pivot-last-reads.json"
    if not saved.is_file():
        pytest.skip("private runs")
    data = r.run(p.ROOT)
    assert data["results"]["tests"] == 2152
    r.stats.write(tmp_path / saved.name, data)
    assert saved.read_bytes() == (tmp_path / saved.name).read_bytes()
    assert json.loads(saved.read_text())["tokens"] == r.verify.TOKENS
