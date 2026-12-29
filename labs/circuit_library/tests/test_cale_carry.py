import numpy as np
import pytest

from experiments.cale import carry_data as data
from experiments.cale import carry_plan as p
from experiments.cale import carry_report as report


def test_only_earlier_context_changes_between_donors():
    assert p.unique() == 8400
    for s, name in p.SEEDS.items():
        assert p.verify(p.ROOT / name) == s
        rows = p.generate(s)
        for i, base in enumerate(rows):
            pos = p.positions(base)
            assert len({k for v in pos.values() for k in v}) == 6
            assert (pos["tag"][0] > pos["other"][-1]) == bool(base["region"])
            for bit in p.MODES.values():
                a, b = rows[i ^ bit], rows[i ^ bit ^ 4]
                assert a["prompt_gold"] == b["prompt_gold"] == base["prompt_gold"]
                assert a["question"] == b["question"] == base["question"]
                assert a["options"] == b["options"]
                assert [
                    u == v for u, v in zip(a["letters"], b["letters"], strict=True)
                ] == base["candidate"]
                assert (a["options"] == base["options"]) == (bit == 0)


def test_negative_control_and_each_replay_are_verified_individually():
    assert len(set(data.keys(1))) == 81
    assert len(set(data.keys(0))) == 9
    for region in (0, 1):
        fixture = {k: np.zeros((48, 16, 4)) for k in data.keys(region)}
        data.validate(fixture, "aligned", region)
        for l in data.LAYOUTS:
            key = data.names(l, "rescue" if region else "both")
            fixture[key][5, 8, 3] = 1
            with pytest.raises(ValueError):
                data.validate(fixture, "moved", region)
            fixture[key][5, 8, 3] = 0


def test_path_requires_a_block_and_correct_reinsertion_under_controls():
    shape = (96, 16)
    target = np.zeros(shape, dtype=int)
    native = np.eye(4)[target]
    alt = np.eye(4)[1 - target]
    x = {k: native for k in data.keys(1)}
    for k in ("both", "second", "keep", "rescue", "near", "block.n0", "block.n1"):
        x[data.names("live", k)] = alt
    events, v = report.metrics(x, (target, 1 - target, target), "live")
    assert events["counts"]["strict"] == 1536
    assert events["counts"]["block"]["A"]["on_strict"] == 1536
    assert events["counts"]["exclusive"]
    stats = report.contrasts(v["switch"])
    assert all(
        stats[k]["pass"]
        for k in ("both", "second", "keep", "block", "second_over_first")
    )
    assert not any(stats[k]["pass"] for k in ("first", "spill", "first_over_second"))
    for test, key in (("block", "block.n0"), ("both", "other"), ("keep", "keep.n1")):
        actual = v["switch"].copy()
        actual[key] = actual[test]
        assert not report.contrasts(actual)[test]["pass"]


def test_ties_and_third_letter_are_not_strict_switches():
    target = np.zeros((96, 16), dtype=int)
    x = {k: np.eye(4)[target] for k in data.keys(1)}
    b = x["live.both"]
    b[:, 0] = 0
    b[:, 1] = [0, 0, 1, 0]
    b[:, 2] = [0, 1, 0, 0]
    events, _ = report.metrics(x, (target, target + 1, target), "live")
    assert events["counts"]["strict"] == 96
    assert events["arms"]["both"]["any"] == 288
    assert events["arms"]["both"]["ties"] == 96


def test_reconstruction_requires_matching_target_not_largest_change():
    from experiments.cale import carry_endpoint as endpoint
    from experiments.cale import lab_plan, preflight

    assert lab_plan.digest(endpoint.PLAN) == endpoint.SIGNATURE
    assert endpoint.PLAN == preflight.read(p.ROOT / "carry-endpoint-plan.json")
    y = np.zeros((96, 16), dtype=int)
    orig = np.eye(4)[y]
    changed = np.eye(4)[1 - y]
    x = {k: orig for k in data.keys(1)}
    for k in ("both", "keep", "near", "block.n0", "block.n1"):
        x["live." + k] = changed
    rec, _ = endpoint.panel(x, (y, 1 - y, y), "live")
    assert rec["reconstruction"]
    x["live.keep"] = orig * 5
    rec, _ = endpoint.panel(x, (y, 1 - y, y), "live")
    assert not rec["reconstruction"]
    assert rec["keep"]["distances"]["margin"]["mean"] == 6


def test_archive_covers_all_placement_controls_and_both_independent_replays():
    from experiments.cale import preflight

    audit = preflight.read(p.ROOT / "carry-audit.json")
    endpoint = preflight.read(p.ROOT / "carry-endpoint.json")
    for group in p.COHORTS:
        for mode in p.MODES:
            raw, y, refs = data.gather(group, mode)
            entry = audit["groups"][group]["modes"][mode]
            assert entry["refs"] == refs
            assert endpoint["groups"][group]["modes"][mode]["refs"] == [
                v["trial"] for v in refs
            ]
            for layout in data.LAYOUTS:
                stats, _ = report.metrics(raw, y, layout)
                assert entry["layouts"][layout]["counts"] == stats["counts"]
                assert stats["counts"]["rescue"]["both"]["scores"] == 1536
                assert stats["counts"]["revert"]["A"]["scores"] == 1536
