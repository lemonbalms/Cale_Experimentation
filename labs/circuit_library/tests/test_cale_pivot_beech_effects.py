"""Check arithmetic, matching, transfer and strict native changes on fixed fixtures."""

import numpy as np
import pytest

from experiments.cale import pivot_beech as p
from experiments.cale import pivot_beech_data as d
from experiments.cale import pivot_beech_effects as e
from experiments.cale import pivot_beech_operands as ops
from experiments.cale import pivot_beech_report as r


def test_transfer_is_an_increment_and_checks_both_host_and_donor():
    a, b = {}, {}
    for host, start in ((a, 256.0), (b, 3.0)):
        operand = np.full((64, 2, 3), start)
        host.update(operands=operand, changes={}, foreign={}, steps={})
        for k in p.SOURCES:
            host["changes"][k] = {"operands": operand + 1}
        host["steps"] = {"cross": [[1, 1]] * 64, "core": [[1, 1]] * 64}
    for k in p.SOURCES:
        a["foreign"][k] = {"realized": np.zeros((64, 2))}
        b["foreign"][k] = {"realized": np.ones((64, 2))}
    d.check_transfer(a, b)
    d.check_transfer(b, a)
    a["foreign"]["pulse"]["realized"][1, 1] = 1
    with pytest.raises(ValueError, match="foreign rounding"):
        d.check_transfer(a, b)
    b["steps"]["cross"] = [[2, 2]] * 64
    with pytest.raises(ValueError, match="cue dose"):
        d.check_transfer(b, a)


def test_bfloat_ties_and_gate_identity():
    np.testing.assert_array_equal(
        d.bf16(np.array([257.0, 259.0, -257.0, -259.0])), [256, 260, -256, -260]
    )
    x = np.zeros((64, 2, 3))
    x[:] = [3, 5, 15]
    d.check_operands(x)
    x[20, 1, 0] = -3
    with pytest.raises(ValueError, match="product"):
        d.check_operands(x)


def test_margin_against_whole_vocabulary_including_tied_c():
    rows = np.array(
        [
            [2, 1, 5, 0, 3, 902, 45, 4, 3, 4, 6, 3],
            [3, 0, 4, 0, 5, 40, 239, 5, 3, 5, 5, 6],
            [5, 0, 5, 0, 3, 32, 920, 5, 4, 4, 3, 4],
            [3, 0, 2, 0, 6, 53, 239, 6, 3, 5, 5, 7],
        ],
        float,
    )
    truth = np.array([34, 40, 32, 53])
    np.testing.assert_array_equal(d.margin(rows, truth), [1, 1, 0, 3])
    np.testing.assert_array_equal(d.margin(rows, truth, 9), [0, 0, 1, 1])
    m = e.metrics(rows, truth)
    np.testing.assert_array_equal(m[:, 4], [1, 1, 0, 1])
    np.testing.assert_array_equal(m[:, 0], [1, -1, 1, -3])


def test_unchanged_signed_increment_can_reverse_product_by_base():
    a = np.array([[1.0, 3.0, 3.0]])
    b = np.array([[4.0, 1.0, 4.0]])
    delta = np.array([[-1.0, 1.0]])
    answer = ops.attribute((a, delta), (b, delta))
    assert answer["ff"].item() == -3.0 and answer["ll"].item() == 2.0
    assert answer["increment"].item() == 0.0 and answer["base"].item() == -5.0
    tied = ops.attribute((a, delta), (a, -delta))
    assert tied["base"].item() == 0.0 and tied["increment"].item() == -4.0


def test_repeated_stem_count_excludes_a_single_failed_cue():
    left, right = [], []
    for i in range(4):
        a, b = {}, {}
        for key in ("pair", "foreign", "58", "82"):
            for field in ("C", "S"):
                for tag in ("ideal.", "down.", "frozen.", "mixed.", ""):
                    a[key + "." + tag + field] = np.full(
                        96, -1 if key == "foreign" else 1
                    )
            if key in ("58", "82"):
                for field in ("up", "act", "product"):
                    a[key + "." + field] = np.ones(96)
        b = {key: -v for key, v in a.items()}
        b["pair.mixed.S"][i] = 0
        left.append(a)
        right.append(b)
    counts = r.consistency(left, right)
    assert counts["pair.S"]["all_stages"] == 92 and counts["pair.S"]["mixed"] == [
        92,
        380,
    ]
    assert counts["foreign.S"]["all_stages"] == 96 and counts["82.up"] == [96, 384]


def test_donor_and_host_are_orthogonal_contrasts():
    first = {"pair": np.array([7.0, 2.0, 4.0]), "foreign": np.array([-3.0, 2.0, 1.0])}
    last = {"pair": np.array([-3.0, -2.0, 4.0]), "foreign": np.array([7.0, -2.0, 1.0])}
    contrasts = e.attribution(first, last)
    np.testing.assert_array_equal(contrasts["donor"], [10, 0, 0])
    np.testing.assert_array_equal(contrasts["host"], [0, 4, 0])
    np.testing.assert_array_equal(contrasts["interaction"], [0, 0, 6])


def test_weak_rotation_or_wrong_ending_cannot_be_pooled_away():
    a = np.ones((96, 2, 2))
    b = a.copy()
    b[::3, 1] *= 1.06
    assert not d.pooled_error(a, b)["matched"]
    assert d.pooled_error(a, a)["matched"]
    assert not d.pooled_error(a - a, a - a)["matched"]
    strong = np.ones(96)
    assert e.sign(strong)["pass"]
    strong[-24:] = 0
    assert not e.sign(strong)["pass"]
    with pytest.raises(ValueError, match="paired vote"):
        e.sign(np.ones(192))
    assert not e.contrasts(np.ones(96), {"rival": -np.ones(96)}, True)["verdict"]["pos"]
    assert not e.contrasts(np.ones(96), {}, False)["verdict"]["pos"]


def test_conditional_signal_requires_both_hosts_and_removal():
    keys = {}
    for cue in ("first", "last", "split"):
        suffix = "primary.pulse." + cue
        keys[suffix] = {}
        for name in ("pair", "remove", "foreign", "repair", "donor", "donor_over_host"):
            pos = (cue != "last") != (name == "foreign")
            keys[suffix][name] = {k: {"pos": pos, "neg": not pos} for k in e.METRICS}
    assert r.decisions(keys, "primary", "pulse")["sensitivity"]["tracks_donor"]
    keys["primary.pulse.last"]["foreign"]["S"]["pos"] = False
    assert not r.decisions(keys, "primary", "pulse")["sensitivity"]["tracks_donor"]
    keys["primary.pulse.first"]["remove"]["S"]["pos"] = False
    assert not r.decisions(keys, "primary", "pulse")["sensitivity"]["both"]
