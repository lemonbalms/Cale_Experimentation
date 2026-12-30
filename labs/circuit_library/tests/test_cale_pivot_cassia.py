import json

from experiments.cale import pivot_cassia as p


def test_counterbalanced_identical_list_and_exact_answer_controls():
    assert p.spec() == json.loads((p.ROOT / "pivot-cassia-inputs.json").read_bytes())
    seen = set()
    for i in range(0, 24, 4):
        for z in range(4):
            assert p.words(i + z) == p.words(i)
        assert len(p.words(i)) == 96
        for x, y in p.words(i):
            a, b = p.position(i), p.position(i + 1)
            assert x[a] == y[b] == "B" and x[b] == y[a] != "B"
            assert x.count("B") == 1 + int(i // 4 % 3 == 2)
            if i // 4 % 3 == 2:
                assert x[4] == y[4] == "B"
            assert [k for k in range(6) if x[k] != y[k]] == [a, b]
            key = frozenset(x)
            assert key not in seen
            seen.add(key)
    assert len(seen) == 576 and p.TAILS == 29952
