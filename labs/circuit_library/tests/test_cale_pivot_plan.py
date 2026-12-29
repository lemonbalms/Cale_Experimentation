from experiments.cale import pivot_plan as p


def test_disjoint():
    words = p.sample()
    assert len({frozenset(w) for w in words}) == len(words) == 216
    assert all(len(w) == len(set(w)) == 4 and set(w).isdisjoint(p.DONOR) for w in words)
    for s in words:
        group = p.prompts(s)
        assert len(set(group)) == 8
        assert all(x.endswith('["' + '", "'.join(s) + '"]') for x in group)


def test_transplant_respects_boundaries_and_source_orientation():
    import pytest

    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_gpu as gpu

    h = torch.zeros(8, 14, 2, 3)
    starts = [9, 9, 10, 10, 11, 11, 12, 12]
    d = h.clone()
    for j in range(4):
        d[2 * j + 1] = j + 1
    for tag, size in (("cross1", 8), ("span2", 7), ("quiet", 7), ("decoy", 8)):
        y = gpu.modify(h, d, starts, tag)
        for i, e in enumerate(starts):
            expect = 4 if tag in ("quiet", "decoy") else 1 + (i // 2 + int(tag[-1])) % 3
            assert y[i, e - size : e].eq(expect * (-1) ** (i % 2)).all()
            assert not y[i, : e - size].count_nonzero() and not y[i, e:].count_nonzero()
    h[1::2, 4:] = 1
    assert gpu.modify(h, d, starts, "rebuild").equal(h)
    diff = sum(gpu.modify(h, d, starts, t) - h for t in ("cue", "bridge", "seen"))
    assert (h + diff).equal(h[torch.arange(8) ^ 1])
