import itertools
import json

import numpy as np
import pytest

from experiments.cale import pivot_cube_report as r


def test_sum_over_orders_agrees_with_all_720_paths_at_each_stem():
    y = np.random.default_rng(154).normal(size=(64, 96))
    result, edges = r.allocate(y, r.BITS)
    reference = {k: np.zeros(96) for k in r.BITS}
    for order in itertools.permutations(r.BITS):
        mask = 0
        for k in order:
            updated = mask | r.BITS[k]
            reference[k] += (y[mask] - y[updated]) / 720
            mask = updated
    for k, x in reference.items():
        np.testing.assert_allclose(result[k], x, atol=1e-13)
        assert len(edges[k]) == 32
    interactions = r.interaction(y)
    for mask in range(64):
        np.testing.assert_allclose(
            sum(interactions[k] for k in range(64) if mask & k == k),
            y[0] - y[mask],
            atol=1e-12,
        )


def test_known_joint_interaction_and_negative_contributor():
    y = np.array(
        [
            [12 - 2 * (i & 1) + 3 * bool(i & 2) - 6 * ((i & 3) == 3)] * 96
            for i in range(64)
        ]
    )
    controls = {
        word + "." + label: y[host * 63].copy()
        for host, word in enumerate(r.FORMS)
        for label in r.p.CONTROLS
    }
    out, _ = r.contrasts(y, controls)
    for k, e in {
        "first.head": 2,
        "first.even": -3,
        "last.head": 8,
        "share.head": 5,
        "share.even": 0,
        "group.context": 0,
        "interaction.Answer": 6,
        "orthogonal.Answer.minus": 8,
        "orthogonal.Reply.plus": 2,
    }.items():
        np.testing.assert_allclose(out[k], e, atol=1e-12)


def test_peer_sign_and_clean_branch_are_distinct():
    score = {
        f"{key}.{mode}": {
            metric: np.full((96, 2), v) for metric, v in (("lead", q * 3), ("diff", q))
        }
        for key in [
            *(f"{i:02d}" for i in range(64)),
            *(word + "." + k for word in r.FORMS for k in r.p.CONTROLS),
        ]
        for mode, q in zip(r.p.MODES, (4, 2), strict=True)
    }
    for k, x, y in (("loss", 2, -2), ("lead", 6, 6), ("clean", 12, 12)):
        assert (r.endpoint(score, k, 0)[0] == x).all() and (
            r.endpoint(score, k, 1)[0] == y
        ).all()


def test_guard_against_zero_or_mismatched_head_controls():
    x = np.tile([4.0, 4.0, 0.0, 4.0, 0.0], (64, 1))
    assert r.matched(x)["pass"]
    x[0, 1] = 20
    assert not r.matched(x)["pass"]
    x[0, 2] = 1000
    with pytest.raises(ValueError, match="geometry"):
        r.geometry(x)


def test_reject_broken_gain_and_incomplete_scores():
    jobs = json.loads((r.p.ROOT / "pivot-401/cube-0.json").read_text())["rows"]
    a, b = jobs[0], jobs[2]
    r.validate(a, b, 0)
    b["gains"]["10"][0][1] += 1
    with pytest.raises(ValueError, match="gain"):
        r.validate(a, b, 0)
    b["gains"]["10"][0][1] -= 1
    a["scores"].pop("00.clean")
    with pytest.raises(ValueError, match="crossed"):
        r.validate(a, b, 0)


def test_replay_scores_controls_and_selection():
    result = r.main()
    assert result == json.loads((r.p.ROOT / "pivot-cube.json").read_text())
    for row in result["cells"].values():
        for key, x in row["verdict"].items():
            if x["consistent"]:
                assert row["eligible"] and x["endpoint"] and x["specific"]
                if key == "head":
                    assert row["dose"]
                    assert all(
                        test["pass"]
                        for name, test in row["tests"].items()
                        if ".orthogonal." in name
                        and name.endswith(".pos")
                        and name.startswith(("cue.", "loss."))
                    )
