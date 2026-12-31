"""Confirm prompt novelty and four-way addressing before replay."""

import json

from experiments.cale import pivot_parity as p


def test_binding_lists_do_not_repeat_and_other_frame_is_addressable():
    assert p.spec() == json.loads((p.ROOT / "pivot-parity-inputs.json").read_bytes())

    def sets(m):
        return {frozenset(w) for s in m.stems() for arm in p.variants(s) for w in arm}

    now = sets(p)
    assert len(now) == 4 * 192
    for m in (p.last, p.last.last, p.last.last.last, p.last.last.last.last):
        assert not now.intersection(sets(m))
    for i in range(p.CELLS):
        b, c, f, q = p.indices(i)
        assert p.indices(i ^ 2) == (b, c, 1 - f, q)
        assert p.indices(i ^ 1) == (b, c, f, 1 - q)
        assert p.words(i) == p.words(i ^ 1) == p.words(i ^ 2)
        for a, r in zip(p.words(i), p.rival(i), strict=True):
            for z in range(2):
                assert a[z][p.position(i)] != r[z]
                assert a[z][1:5] == a[1 - z][1:5]
                if c != 1:
                    assert a[z][p.position(i)] == a[1 - z][5 - p.position(i)]
                else:
                    assert a[z][0] == a[z][5]


def test_binding_tests_and_controls_are_frozen():
    assert len(p.NAMES) == len(set(p.NAMES)) == 58
    assert len(p.TESTS) == len(set(p.TESTS)) == 22
    assert p.TAILS == 13824
    assert p.NAMES[0] == "native"
    assert all(name in p.TESTS for name in p.MATCH)
