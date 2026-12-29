import pytest


def test_physical_component_reload_reverses_only_its_coordinates(tmp_path):
    torch = pytest.importorskip("torch")
    from experiments.cale import shelf_pack as b

    gu = torch.arange(4 * 8 * 3, dtype=torch.bfloat16).reshape(4, 8, 3)
    down = torch.arange(4 * 3 * 4, dtype=torch.bfloat16).reshape(4, 3, 4)
    a, c = gu.clone(), down.clone()
    part = b.extract(gu, down, torch.tensor([1, 7, 9]))
    item = b.put(tmp_path, "count", part)
    manifest = {
        "schema": b.SCHEMA,
        "revision": b.preflight.REVISION,
        "files": {"count": item},
    }
    b.apply(a, c, part, erase=True)
    assert not b.exact(a, c, part)
    assert (
        torch.equal(gu[3], a[3])
        and not a[0, 1].any()
        and not a[1, 7].any()
        and not c[2, :, 1].any()
    )
    b.apply(a, c, b.get(tmp_path, manifest, "count"), erase=False)
    assert torch.equal(gu, a) and torch.equal(down, c)
    with pytest.raises(ValueError, match="incompatible"):
        b.get(tmp_path, manifest | {"revision": "other"}, "count")
    item["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="incompatible"):
        b.get(tmp_path, manifest, "count")
