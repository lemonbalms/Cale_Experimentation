import numpy as np
import pytest

from experiments.cale import pivot_writer as p


def test_disjoint_canonical_eight_positions():
    prior = [
        p.dial.TASK.sample(),
        *p.dial.previous.panels(),
        *p.dial.panels(),
        *p.edge.panels(),
        *p.panels(),
    ]
    assert len({frozenset(w) for group in prior for w in group}) == 984
    assert len(p.I) == 32 and p.inputs()["base"]["start"] == [48, 48]
    assert len(p.ROUTES["seps"]) == len(p.ROUTES["tail"]) == 7


def test_endpoint_writes_are_scored_on_both_cues():
    x = {
        t: {
            k: np.ones((96, 2), dtype=int)
            for k in ("native", "other", "gap", "target_gap")
        }
        for t in p.TAGS
    }
    for t, g in enumerate(p.GOALS):
        x[g + ".set"]["other"][:, t] = 0
        x[g + ".set"]["native"][:, 1 - t] = 0
    assert p.chains(x)["set"].min() == 1
    r = p.terms(x)
    assert r["set.set-opposite.0.0.wins"][0].min() == 1 and len(r) == 86


def test_disk_reload_and_independent_request_without_label(tmp_path):
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_writer_gpu as m

    file = tmp_path / "direction.safetensors"
    v = torch.zeros((8, 6), dtype=torch.float64)
    v[1, 0] = 2
    center = torch.full_like(v, 5)
    sha = m.save(file, center, v)
    axis = m.read(file, sha, "cpu")
    x = torch.full_like(v, 4.5)
    for q in (-0.5, 0.5):
        out = m.render(x, axis, q)
        assert out[1, 0] == 5 + q * 2
        assert (out != x).sum() == 1
        for turn in (-1, 1):
            rot = m.render(x, axis, q, turn) - x
            assert (rot * v).sum() == 0 and rot.square().sum() == (
                out - x
            ).square().sum()
        assert m.render(torch.stack((x, x + 2)), axis, q)[0].equal(out)
    with pytest.raises(ValueError):
        m.read(file, "bad", "cpu")


def test_delimiter_and_tail_hooks_do_not_change_letters():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_writer_gpu as m

    h = torch.arange(64 * 23 * 4).view(64, 23, 4)
    new = m.change(h, 5).view(32, 2, 23, 4)
    orig = h.view(32, 2, 23, 4)
    for g in p.GOALS:
        for name in ("tail", "seps"):
            for direction, i in (("hold", 0), ("send", p.I[g + ".set"])):
                idx = p.I[g + "." + direction + "_" + name]
                for k in range(23):
                    assert new[idx, :, k].equal(
                        orig[i if k - 5 in p.ROUTES[name] else idx, :, k]
                    )
