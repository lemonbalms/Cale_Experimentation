"""Keep out-of-list errors distinct from ties and in-list substitutions."""

from experiments.cale import pivot_neighbor_outside as o


def test_outside_uppercase_counts_use_only_absent_unique_winners():
    seq = [
        (0, "BOEWXH", 52, True),
        (0, "BXYZHL", 52, True),
        (1, "BUJDKE", 52, True),
        (3, "BNFJQV", 52, False),
        (103, "VEQMLG", 332, True),
        (104, "UQBGLF", 52, True),
    ]
    stats = o.table(
        [
            (s, o.outside(word, token, word[0], unique), word)
            for s, word, token, unique in seq
        ]
    )
    assert stats == {
        "n": 6,
        "noU": 4,
        "uBlocks": [2, 0],
        "uStems": 1,
        "outside": 3,
        "foreign": {"U": 2, "id-332": 1},
        "counts": {"U": 2, "inside": 1, "tie": 1, "id-332": 1, "correct": 1},
    }
