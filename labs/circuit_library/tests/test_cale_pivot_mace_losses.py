from experiments.cale.pivot_mace_losses import winner


def test_other_letter_cannot_be_assumed_to_be_the_opposite_endpoint():
    tokens = [33, 34, 35, 36, 37, 38]
    for k, expected in [(38, "opposite"), (36, "interior"), (803, "outside")]:
        y = [0, 1, 0, 0, 1, k, 33, 2, 1, 1]
        assert winner(y, tokens, 0) == expected
        y[8] = 2
        assert winner(y, tokens, 0) == "tie"
    assert winner([0, 1, 0, 0, 1, 33, 22, 2, 1, 2], tokens, 5) == "opposite"
    assert winner([0, 2, 0, 0, 2, 33, 22, 2, 1, 1], tokens, 0) == "correct"
