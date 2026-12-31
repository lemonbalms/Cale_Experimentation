"""Input separation and inference-only transfer from the archived direction."""

import json

import pytest

from experiments.cale import pivot_portage as p


def test_independent_sets_and_answer_roles():
    assert p.spec() == json.loads((p.ROOT / "pivot-portage-inputs.json").read_bytes())
    assert (
        len(set(json.loads((p.ROOT / "pivot-portage-tokens.json").read_bytes()))) == 3
    )
    assert len(p.ANCHORS) == 8 and p.N == 24
    assert [p.side(j) for j in range(8)] == [0, 1] * 4
    assert len(set(p.ARMS)) == 8 and p.CALLS == (72,) * 34 + (240,) * 6
    assert len({frozenset(s) for s in p.digits()}) == 192
    current = {frozenset(w) for s in p.stems() for w in p.panels(s)}
    assert len(current) == 576
    assert current.isdisjoint(
        frozenset(w)
        for s in p.p.stems()
        for pair in p.p.diction.prev.variants(s)
        for w in pair
    )
    for n, (task, role, side) in enumerate(p.FRESH, 8):
        for j in range(3):
            labels = p.labels(j, n)
            assert len(labels) == 64 and p.side(n) == side
            for (gold, near, far), word in zip(
                labels, p.words(j, task, role), strict=True
            ):
                assert len(set(word)) == 6
                if task == "max":
                    assert [gold, near, far] == [
                        ord(c) - 33
                        for c in sorted(word, reverse=True)[:2] + [min(word)]
                    ]
                else:
                    assert ("U" in word) == (role != "absent")
                    assert (gold == 52) == (role == "answer")
                    assert (far == 52) == (role == "distractor")


def test_loaded_edits_and_reversal_do_not_mutate_residual():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_portage_gpu as g

    path = p.ROOT / "pivot-745" / p.bundle.NAME
    if not path.is_file():
        pytest.skip("recreate the 745 direction first")
    tool = p.bundle.Intervention(path)
    d = torch.from_numpy(p.bundle.decode(path.read_bytes()).copy())
    torch.manual_seed(753)
    x = torch.randn(3, 64, 8192).bfloat16()
    before = x.clone()
    forward = g.changes(x, tool, d, 0)
    back = g.changes(x, tool, d, 1)
    assert x.equal(before)
    assert set(forward) == set(p.ARMS[1:])
    for row, other, name in (
        (forward, back, "toCapital"),
        (back, forward, "toUppercase"),
    ):
        assert row["mean"].equal(tool.apply(x, layer=34, direction=name)[:, 59:61])
        assert row["negative"].equal(other["mean"])
        for i in (0, 1):
            assert row[f"only{59 + i}"][:, i].equal(row["mean"][:, i])
            assert row[f"only{59 + i}"][:, 1 - i].equal(x[:, 60 - i])
