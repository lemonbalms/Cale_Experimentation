"""Check the exploratory decomposition without treating its rows as fresh trials."""

import pytest

from experiments.cale import trio_scan as scan


def test_all_corners_and_neutral_reads_must_replay():
    assert len(set(scan.PATHS.values())) == len(scan.PATHS) == 124
    src = {k: [1, 2, 3, 4] for k in scan.p.ARMS}
    z = {k: [1, 2, 3, 4] for k in scan.KEYS}
    scan.replay(z, src)
    for k in (
        "pass.h00",
        "cut.0hh",
        "pass.hhh",
        "cut.v",
        "pass.none",
        "cut.undo",
        "cut.all",
    ):
        with pytest.raises(ValueError, match="corner replay"):
            scan.replay(z | {k: [2, 2, 3, 4]}, src)


def test_group_and_position_complements():
    torch = pytest.importorskip("torch")
    from experiments.cale import trio_scan_gpu as m

    x = torch.zeros(1, 94, 4096)
    y = torch.ones_like(x)
    for key in (*scan.REGIONS, *(f"head{j}" for j in range(16))):
        a = m.restrict("only." + key, x, y)
        b = m.restrict("except." + key, x, y)
        assert torch.equal(a + b, y)
        assert int(a.sum()) == (
            len(scan.REGIONS[key]) * 4096 if key in scan.REGIONS else 94 * 256
        )
    raw = {k: v[:, :512] for k, v in (("k", x[:, 0]), ("v", x[:, 0]))}
    donor = {k: torch.ones_like(v) for k, v in raw.items()}
    for g in (0, 1):
        partial = m.project_group(raw, donor, g)
        assert all(v.sum() == 256 for v in partial.values())
        assert torch.equal(
            m.projected_output(x, y, g)[:, :, g * 2048 : (g + 1) * 2048], y[:, :, :2048]
        )
    assert x.sum() == 0 and y.min() == 1


def test_raw_group_mapping_equals_restricted_writes_on_a_causal_attention_mock(
    monkeypatch,
):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from experiments.cale import trio_scan_gpu as m

    layer = SimpleNamespace(
        layer_type="indexed_attention",
        ple=None,
        self_attn=SimpleNamespace(
            k_proj=torch.nn.Identity(),
            v_proj=torch.nn.Identity(),
            o_proj=torch.nn.Identity(),
        ),
    )

    def forward(layer, info, h):
        a = layer.self_attn
        kv = a.k_proj(h) + a.v_proj(2 * h)
        output = (
            kv.cumsum(1)
            .view(1, 94, 2, 256)
            .repeat_interleave(8, 2)
            .reshape(1, 94, 4096)
        )
        return h + a.o_proj(output).reshape(1, 94, 2, 8, 256).sum(3).reshape(1, 94, 512)

    monkeypatch.setattr(m.st, "forward", forward)
    x = torch.zeros(1, 94, 512)
    y = x.clone()
    y[:, 55] = 1
    controls = (
        "0",
        "a",
        "b",
        "h",
        "va",
        "vb",
        "v",
        "all",
        "none",
        "undo",
        "only.first",
        "except.first",
    )
    r = m.changes(layer, {}, x, y, controls, True)
    assert torch.equal(r["0"], x) and torch.equal(r["h"], r["all"])
    assert torch.equal(r["a"] + r["b"], r["h"])
    assert torch.equal(r["va"] + r["vb"], r["v"])
    assert torch.equal(r["only.first"] + r["except.first"], r["h"])
    assert r["h"][:, 56:].min() > 0 and r["h"][:, :56].max() == 0
