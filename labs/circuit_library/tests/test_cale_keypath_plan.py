"""Freeze the factorial edits, wrong-key controls and independent panels."""

import pytest

from experiments.cale import keypath_plan as p


def test_all_key_subsets_and_matched_replacements_share_the_same_value():
    assert len(p.ARMS) == len(set(p.ARMS)) == 132
    assert len(set(p.READS.values())) == len(p.READS) == 35
    assert set(p.grid.KEYS) <= set(p.ARMS)
    assert len(p.TAGS) == 8
    for tag in p.TAGS:
        assert p.READS[tag] == tag and set(tag) <= set("bv")
    for c in p.CONTROLS:
        assert c * 3 in p.READS
        for i in p.SITES:
            t = p.substitute("bbb", i, c)
            assert t.count("b") == 2 and p.READS[t] == t
    for d in p.MODES:
        for a in p.grid.PAIRS:
            for role in "0kvb":
                assert p.grid.code(d, a) + role in p.READS
    with pytest.raises(ValueError):
        p.substitute("bbb", 25, "v")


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
