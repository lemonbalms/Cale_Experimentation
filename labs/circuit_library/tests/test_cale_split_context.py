"""Check the eight measured combinations independently of the observed counts."""

import numpy as np
import pytest

from experiments.cale import split_context as c


def test_reverse_components_are_complements_not_repeated_forward_states():
    z = np.arange(8 * 4).reshape(8, 4)

    def pair(k):
        return np.stack([z[k], z[7 - k]])

    assert np.array_equal(c.cube(pair(0), {i: pair(i) for i in (1, 2, 3)}), z)
    with pytest.raises(ValueError):
        c.cube(pair(0), {i: pair(i) for i in (1, 2)})


@pytest.mark.parametrize("mask", [3, 5, 7])
def test_exact_conjunction_and_interaction_allocation(mask):
    labels = np.array([int(i & mask == mask) for i in range(8)])
    p = c.patterns(labels[None, :], 0)
    name = c.plan.ORDER[mask]
    assert p["joint"] == 1 and p["exact"][name] == 1 and p["minimal"] == {name: 1}
    assert p["given_joint"] == {{3: "D_only", 5: "R_only", 7: "neither"}[mask]: 1}
    v = c.split(1 - 2 * labels)
    assert v["total"] == 2
    assert v["D_average"] == {3: 2, 5: 0, 7: 1}[mask]
    assert v["R_average"] == {3: 0, 5: 2, 7: 1}[mask]


def test_interaction_zero_with_additive_scores_despite_joint_winner():
    m = np.array([5 - sum(2 for k in [1, 2, 4] if i & k) for i in range(8)])
    assert c.patterns((m < 0).astype(int)[None, :], 0)["exact"]["LDR"] == 1
    assert all(v == 0 for v in c.split(m).values())


def test_multiple_minimal_sets_native_errors_distractors_and_ties():
    labels = np.array(
        [[2, 2, 2, 3, 2, 3, 2, 3], [2, 2, 2, 4, 2, 0, 2, 3], [2, 2, 2, 3, 2, 3, 2, 4]]
    )
    v = c.patterns(labels, 2)
    assert v["minimal"] == {"LD+LR": 1, "LDR": 1, "native_error": 1}
    assert v["given_joint"] == {"either": 1, "ambiguous": 1}
    assert v["histogram"]["CCC=CACD"] == 1


def test_input_pair_uses_actual_first_or_last_question_and_protects_digits():
    rows = c.p.generate(280320)
    assert [c.verify_pair(*rows[j : j + 2]) for j in (0, 8, 16, 24)] == [0, 1, 2, 3]
    a, b = rows[:2]
    with pytest.raises(ValueError):
        c.verify_pair(a, b | {"options": b["options"][::-1]})


def test_path_must_hold_in_the_same_pairs_and_requires_exact_recovery():
    orig = np.array([[0, 1, 0, 0]] * 2)
    edited = np.array([[1, 0, 0, 0]] * 2)
    scores = {k: orig.copy() for k in c.p.ARMS}
    scores["edit"] = scores["rescue"] = edited.copy()
    scores["keep"] = edited.copy()
    scores["keep"][1] = orig[1]
    scores["block"][0] = edited[0]
    counts, terms = c.omission(scores, orig, 0)
    assert (counts["response"], counts["path"], len(terms)) == (2, 0, 17)
    scores["revert"][0, 2] = -1
    with pytest.raises(ValueError):
        c.omission(scores, orig, 0)
