import json

import pytest

from experiments.cale import pivot_cube as p


@pytest.mark.parametrize("host", [0, 1])
def test_restored_score_compares_to_the_correct_native_corner(monkeypatch, host):
    pytest.importorskip("torch")
    from experiments.cale import pivot_cube_gpu as g

    key = p.score_key(63 * host, "clean")

    def run(layer, lm, head, t):
        assert next(iter(t["tails"])) == "native.clean"
        assert t["tails"]["native.clean"] == key
        t["out"] = {"scores": t.pop("tails")}

    monkeypatch.setattr(g.prior, "late", run)
    t = {"tails": {key: key, "01.swap": "paired"}}
    g.late(None, None, None, t)
    assert t["out"]["scores"] == {key: key, "01.swap": "paired"}


def test_prefix_equality_is_required_and_both_packings_recover_every_position(
    monkeypatch,
):
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_fold_gpu as f

    def apply(x, i, w):
        return x + 2 * i[:, :2] + 3 * w[:, :2]

    class Toy(t.nn.Module):
        ex = 0

        def forward(self, x, i, w):
            return apply(x, i, w)

    monkeypatch.setattr(f.tally, "fixed", lambda e, x, i, w: apply(x, i, w))
    inv = f.plan("cpu", False)[1]
    x = inv[:, None].expand(-1, 2).float()
    ids = inv[:, None].expand(-1, 8).clone()
    w = ids.float()
    for audit in (True, False):
        fold = f.Fold(Toy(), audit)
        for roll in (0, 17 * 64):
            args = tuple(v.roll(roll, 0) for v in (x, ids, w))
            assert fold(*args).equal(apply(*args))
        assert fold.fallback == 0 and fold.calls == 2
    for arg in (x, ids, w):
        x0, i0, w0 = x.clone(), ids.clone(), w.clone()
        pair = (x0, i0, w0)[next(i for i, v in enumerate((x, ids, w)) if v is arg)]
        pair[64, 0] += 1
        fold = f.Fold(Toy())
        assert fold(x0, i0, w0).equal(apply(x0, i0, w0)) and fold.fallback == 1


def test_disjoint_and_complete_assignment():
    assert p.spec() == json.loads((p.ROOT / "pivot-cube-inputs.json").read_text())
    seen, full = p.history()
    for x, y in p.pairs():
        assert frozenset(x[:-1]) not in seen and x[:-1] == y[:-1]
        assert not {frozenset(x), frozenset(y)} & full
        seen.add(frozenset(x[:-1]))
        full.update(map(frozenset, (x, y)))
    assert len(full) == 4032
    assert {
        p.mask_for(host, i, s)
        for i in range(16)
        for s in (True, False)
        for host in (0, 1)
    } == set(range(64))


def test_sources_independent_of_context_and_safe_restoration():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_cube_gpu as g

    head = t.arange(4 * 32 * 128).reshape(4, 32, 128)
    other = head + 100000
    z = t.tensor([[1, 2, 3, 4]])
    for mask in range(16):
        y = g.gather_heads(head, other, mask, "swap")
        assert y[:, 5].equal((other if mask & 1 else head)[[1, 0, 3, 2], 5])
        assert y[:, [0, 4, 6, 31]].equal(
            (other if mask & 4 else head)[:, [0, 4, 6, 31]]
        )
        assert g.gather_logits(z, z + 5, mask).tolist() == [
            [j + 5 * int(bool(mask & (8 if j % 2 else 2))) for j in range(1, 5)]
        ]
    assert head[0, 5, 0].item() == 640
    grid, stats = g.head_controls(head[:, 5].float(), other[:, 5].float())
    assert set(grid) == {"plus", "minus"}
    assert (
        stats[:, 0].equal(stats[:, 1])
        and stats[:, 1].equal(stats[:, 3])
        and not stats[:, 2::2].any()
    )


def test_all_crossed_endpoints_and_ordered_native_first():
    pytest.importorskip("torch")
    from experiments.cale import pivot_cube_gpu as g

    def make(host):
        bank = {
            (i, m): (host, i, m)
            for i in (*range(16), *p.CONTROLS, "undo")
            for m in (*p.MODES, "undo")
        }
        return {"bank": bank}

    entries = [make(h) for h in range(2)]
    for h, x in enumerate(entries):
        g.assemble(x, entries[1 - h], h)
    for mask in range(64):
        s = (mask >> 4) & 1
        for mode in p.MODES:
            assert entries[mask >> 5]["tails"][p.score_key(mask, mode)] == (
                s,
                (mask & 15) ^ (15 * s),
                mode,
            )
