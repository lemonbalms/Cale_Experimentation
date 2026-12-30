import json

from experiments.cale import pivot_chervil as p


def test_folded_stems_are_fresh_and_each_pair_shares_prefix():
    five, six, mid = p.history()
    upper = {frozenset(c.upper() for c in m) for m in mid}
    assert len(p.stems()) == 192
    assert p.spec() == json.loads((p.ROOT / "pivot-chervil-inputs.json").read_bytes())
    for i, (m, n) in enumerate(p.stems()):
        k = frozenset(m.upper())
        assert len(k | set("BD" + n)) == 7 and k not in upper
        assert sum(c.islower() for c in m) == 1
        upper.add(k)
        for bound, c in enumerate("BD"):
            a, b = p.words(i // 96, bound)[i % 96]
            assert [a, b] == [c + m + n, c + m + "DB"[bound]]
            assert all(frozenset(w) not in five for w in [a[:5], a[1:], b[1:]])
            assert all(frozenset(w) not in six for w in [a, b])


def test_locked_arms_and_comparison_family():
    assert p.CODES == ("BN", "BD", "DN", "DB")
    assert len(p.EFFECTS) == 46 and len(p.ARMS) == 40
    assert p.TAILS == 70656 <= p.FAMILY
