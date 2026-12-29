import pytest

from experiments.cale import pivot_stride as p


def test_disjoint_calibration_panel_and_all_six_stage_masks():
    assert (
        p.frozen()["plan"]
        == "d72aa71cab56bed19e8ab1d4a1ad3c5cd9891875f01889f098306b2b621784bd"
    )
    old, seen = p.history()
    assert p.panels() == p.PLAN["panels"]
    for i, panel in enumerate(p.panels()):
        n = 24 if i else 16
        assert len(panel) == 4 * n
        for j, (a, b) in enumerate(panel):
            assert a[:3] == b[:3] and a[-1] + b[-1] == p.PAIRS[j // n]
            assert frozenset(a[:3]) not in seen
            seen.add(frozenset(a[:3]))
            for w in (a, b):
                assert frozenset(w) not in old and len(set(w)) == 4
                old.add(frozenset(w))
    for key in p.GROUPS:
        s = p.Study(key)
        for i in range(3):
            assert s.metadata(i)["pairs"] == [z[i::3] for z in s.samples()[1:]]
        assert len(s.I) == 16 and s.I["undo"] == 15
    for t in p.TIMES:
        for j in p.TIMES:
            assert p.reads(f"only{t}", j) == (t == j)
            assert p.reads(f"cut{t}", j) == (t != j)


@pytest.mark.parametrize("key", ["stride", "reread"])
def test_fixed_increment_has_opposite_signs_and_exact_undo(key):
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_stride_gpu as g

    t.manual_seed(328)
    s = p.Study(key)
    basis = g.a.directions([t.randn(2, 56) for _ in range(4)])
    d, _, m = [b[2] for b in basis]
    y = t.randn(4, 58, 9).repeat(16, 1, 1)

    def op(k, x):
        return x + k * x.roll(1, -1)

    def run(i, restore=1):
        return g.write(
            1,
            {"lag1": 0, "restore": restore},
            2,
            y,
            op,
            study=s,
            basis=basis,
            group=2,
            layer=i,
        )

    for layer in p.LAYERS:
        out, audit, *rest = run(layer)
        assert audit.shape == (16, 2, 2, 3)
        g.a.validate(out.transpose(1, 2))
        z = g.a.pack(out)[:, :, :, 2:, -2]
        assert t.equal(z[-1], z[0])
        diff = g.a.dot(z - z[0], d)
        for k, v in g.fixed_rows(s, layer, False).items():
            if k != "undo":
                assert t.allclose(diff[s.I[k]], (m.flip(0) - m)[:, None] * v, atol=5e-6)
        if key == "stride":
            assert len(rest) == 2
            for k, value in (
                ("preset", m.flip(0)),
                ("mid", m.mean().expand_as(m)),
                ("self", m),
            ):
                w = z[s.I[k]] - g.a.pack(y)[0, :, :, 2:, -2]
                assert t.allclose(g.a.dot(w, d), value[:, None], atol=3e-6)
            for k in ("equal.rotate", "equal.other", "high.rotate", "high.other"):
                assert diff[s.I[k]].abs().max() < 5e-6
        else:
            assert not rest
    with pytest.raises(ValueError, match="weight repair"):
        run(34, 0)


def test_read_partition_accumulates_each_selected_source_once():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_stride_gpu as g

    s = p.Study("reread")
    h = t.zeros(64, 6, 3)
    for j in p.TIMES:

        def run(repair, j=j, h=h):
            z = g.a.pack(g.reroute(s, h, j, repair).clone())
            if j == 34:
                for k in g.fixed_rows(s, j, repair):
                    if k != "undo":
                        z[s.I[k], :, :, -2] = 1
            z[:, :, :, -1] += z[:, :, :, -2] * (j - 33)
            return z.flatten(0, 2)

        nxt = run(False)
        g.check_routes(s, nxt, j)
        assert min(map(min, g.audit_repair(s, nxt, run(True), j))) > 0
        broken = g.a.pack(run(True)).clone()
        broken[s.I["equal"]] = broken[s.I[f"cut{j}"]]
        with pytest.raises(ValueError, match="failed read repair"):
            g.audit_repair(s, nxt, broken.flatten(0, 2), j)
        with pytest.raises(ValueError, match="failed read repair"):
            g.audit_repair(s, nxt, nxt, j)
        h = nxt
    for j in p.TIMES:
        assert (g.a.pack(h)[s.I[f"only{j}"], :, :, -1] == j - 33).all()
        assert (g.a.pack(h)[s.I[f"cut{j}"], :, :, -1] == 21 - (j - 33)).all()
