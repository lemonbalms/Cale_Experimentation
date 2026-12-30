import pytest

from experiments.cale import pivot_detour as p


def test_reserved_panels_repeat_no_prior_stem_and_one_cue_per_batch():
    prior = p.prev.prev.prev
    old = prior.prev.pairs() + [pair for panel in prior.sets() for pair in panel]
    rows = old + p.pairs()
    assert len({frozenset(x[:-1]) for x, _ in rows}) == len(rows) == 672
    assert len({frozenset(s) for row in rows for s in row}) == 1344
    for i, (x, y) in enumerate(p.pairs()):
        assert x[:-1] == y[:-1] and {x[-1], y[-1]} == set(p.PANELS[i // 96])
    for j in range(3):
        batches = p.layout(j)
        for panel in (0, 1):
            words = batches[panel * 4][0]
            assert len(words) == 64
            assert all(
                batches[panel * 4 + a] == (words, label)
                for a, label in enumerate(p.FRAMES)
            )


def test_single_restoration_reverses_the_declared_bit():
    pytest.importorskip("torch")
    from experiments.cale import pivot_detour_gpu as g

    a = {key: (bits, j, choice) for key, bits, j, choice in g.configurations()}
    for target in p.TARGETS:
        i = a[g.key(target, "insert")]
        v = a[g.key(target, "restore")]
        assert i[0] ^ v[0] == 15
        if target == "part":
            assert i[1] == v[1] == p.SITE and i[2] ^ v[2] == 15 and i[2] == 1 << p.PART
        elif target == "site":
            assert i[0] == 1 << p.SITE
