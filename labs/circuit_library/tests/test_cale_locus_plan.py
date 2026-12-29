"""Protect the separation from the pilots and the two independently graded sets."""

import pytest

from experiments.cale import locus_plan as p


def test_frozen_interventions_and_historical_identity():
    assert len(p.history()) == 11472
    assert p.previous()["fit"] == p.FIT
    assert len(p.WEIGHTS) == len(set(p.WEIGHTS)) == 19
    assert len(p.PATHS) == len(set(p.PATHS)) == 12
    assert p.U == 55 and p.OTHER == 62
    assert p.SITES == (27, 31, 35)
    for stem in ("only", "keep"):
        for pos in (55, 62):
            assert p.POSITIONS[stem + str(pos)] == (pos, stem == "only")
            for name in p.readmap.EDITS:
                assert name + "." + stem + str(pos) in p.WEIGHTS


def test_every_fresh_row_has_all_four_native_versions_and_balanced_letters():
    found = set()
    for s in p.SEEDS:
        rows = p.generate(s)
        assert len(rows) == 192
        for i in range(48):
            block = rows[4 * i : 4 * i + 4]
            assert len({q["question"] for q in block}) == 1
            assert (
                "".join("ABCD"[r["prompt_gold"]] for r in block)
                == p.PAIRS[i % 6] + p.PAIRS[i % 6][::-1]
            )
            key = tuple(sorted(block[0]["options"]))
            assert len(set(key)) == 4 and key not in found
            found.add(key)
    assert len(found) == 192
    with pytest.raises(ValueError):
        p.generate(next(iter(p.trio_plan.SEEDS)))
