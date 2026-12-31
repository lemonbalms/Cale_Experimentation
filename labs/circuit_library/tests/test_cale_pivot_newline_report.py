"""Causal fixtures for joint replay, interaction, and crossed wording effects."""

import numpy as np
import pytest

from experiments.cale import pivot_newline as p
from experiments.cale import pivot_newline_report as r

core = r.core


def fixture(ks, vs, scale=1):
    return np.array(
        [
            np.full(
                96,
                8.0
                - q
                * (1 + g)
                * scale
                * (vs in p.SITES[v])
                * (2 * (ks in p.SITES[k]) - 1),
            )
            for q, g, k, v in p.CORNERS
        ]
    )


def result(f, peer=None, eligible=True):
    d = core.measure(f, p)
    other = core.measure(peer if peer is not None else f * 0, p)
    return core.analyze(r.contrasts(d, other), eligible, design=p, judge=r.decisions)


def test_pair_can_be_required_or_redundant_independently_of_mean():
    pair = result(fixture(58, 58) + fixture(61, 61))
    for mode in p.MODES:
        flags = pair["verdict"]
        assert (
            flags[mode + ".confirmed"]
            and flags[mode + ".stronger"]
            and flags[mode + ".specific"]
        )
        assert pair["means"][mode + ".put.nonadditive"] == 0
    one = result(fixture(58, 58))
    assert one["verdict"]["both.confirmed"]
    assert not one["verdict"]["both.stronger"]
    duplicated = result(fixture(58, 58), fixture(58, 58))
    assert not duplicated["verdict"]["both.specific"]
    for pos in (34, 38, 59, 60):
        assert not result(fixture(pos, pos))["verdict"]["value.confirmed"]


def test_value_localization_does_not_force_key_localization_or_joint_claim():
    out = result(fixture(59, 58) + fixture(60, 61))
    assert out["verdict"]["value.stronger"]
    assert not out["verdict"]["key.confirmed"] and not out["verdict"]["both.confirmed"]
    crossed = result(fixture(58, 61))
    assert crossed["means"]["map.user.assistant"] == 2
    assert crossed["means"]["both.put.nonadditive"] == 2
    assert crossed["means"]["both.back.nonadditive"] == -2


def test_failed_restoration_eligibility_or_gate_vetoes_support():
    f = fixture(58, 58)
    assert not any(result(f, eligible=False)["verdict"].values())
    ix = p.CORNERS.index
    for k in ("all", "none"):
        f[ix((1, 0, k, "no_late"))] = f[ix((1, 0, k, "all"))]
    out = result(f)
    assert out["means"]["value.put.late"] == 2
    assert out["means"]["value.back.late"] == 0
    assert not out["verdict"]["value.confirmed"]
    f = fixture(58, 58)
    for i, (_, g, _, _) in enumerate(p.CORNERS):
        if g:
            f[i] *= -1
    assert not result(f)["verdict"]["both.confirmed"]


def artificial_rows():
    cells = []
    for block in (1, 2):
        for z in (0, 1):
            for n in range(4):
                row = {
                    "block": block,
                    "placement": z,
                    "word": p.LABELS[n // 2],
                    "cue": ("first", "last")[n % 2],
                    "eligible": True,
                }
                x = np.arange(1.0, 97.0) * block * (z + 1)
                data = {
                    "value.put.userLead": x * [2, 4, -2, -6][n],
                    "both.back.half.border": x * [3, 1, 4, 6][n],
                }
                cells.append((row, {("live", "7"): data}))
    return cells


def test_four_prompt_matching_ignores_input_order_and_honors_eligibility():
    cells = artificial_rows()
    w = np.ones((2, 192)) / 192

    def check(rows):
        return r.wording(rows, "live", "7", w)

    x = check(cells)
    assert x == check(cells[::-1])
    assert x["rankReplicated"] and x["weakerReplicated"]
    for k, scale in zip(p.PAIRED, [3, 4, 7, 2, 5], strict=True):
        assert x["positive"][k] == 4
        assert np.allclose(x["ci"][k], [scale * 1.5 * 1.5 * 48.5] * 3)
    cells[0][0]["eligible"] = False
    assert check(cells)["positive"]["listRank"] == 3
    assert not check(cells)["rankReplicated"]
    with pytest.raises(ValueError, match="duplicate"):
        check(cells + [cells[0]])
    with pytest.raises(ValueError, match="incomplete"):
        check(cells[:-1])


def test_rank_average_does_not_override_wrong_direction_in_a_wording():
    cells = artificial_rows()
    for row, values in cells:
        if row["word"] == p.LABELS[1]:
            values["live", "7"]["value.put.userLead"] = np.ones(96)
    d = r.wording(cells, "live", "7", np.ones((2, 192)) / 192)
    assert d["positive"]["crossover"] == 4 and not d["rankReplicated"]
    assert d["rows"][0]["tests"]["sequenceRank"]["negative"]["passed"]
