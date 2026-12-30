from experiments.cale import pivot_screen as p


def test_screening_stems_are_disjoint_from_paired_and_prior_cohorts():
    stems, words = p.inventory()
    paired, screen = p.panels()
    assert len(p.batches()) == 240 and p.frozen()["tokens"]
    for panel in paired:
        assert len(panel) == 96
        for group in panel:
            stem = group[0][0][:4]
            assert frozenset(stem) not in stems
            stems.add(frozenset(stem))
            for ends, four in zip(p.ENDS, group, strict=True):
                assert {stem + c for c in ends} == set(four)
                for w in four:
                    assert frozenset(w) not in words
                    words.add(frozenset(w))
    for panel in screen:
        assert len(panel) == 1536
        for permutations in panel:
            stem = frozenset(permutations[0][:4])
            assert stem not in stems and stem.isdisjoint("ABCDE")
            stems.add(stem)
            assert len(set(permutations)) == 4
            assert all(
                w.endswith("A") and frozenset(w[:4]) == stem for w in permutations
            )
            assert all(stem | {c} not in words for c in "ABCD")
    assert len(stems) == 416 + 192 + 3072
