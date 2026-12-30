"""Independent cohorts and sign-independent checks for the shared path."""

import pytest

from experiments.cale import pivot_injection as p


def test_no_recycled_prefixes_or_lists_and_no_pilot_counted_as_replication():
    panels = p.PLAN["panels"]
    prior = p.prev.PLAN["panels"]
    assert panels[0] == prior[0]
    stems = set()
    seen = set()
    for panel in [*prior, *panels[1:]]:
        for four in panel:
            stem = frozenset(four[0][:4])
            assert len(stem) == 4 and stem not in stems
            stems.add(stem)
            for w in four:
                assert frozenset(w) not in seen
                seen.add(frozenset(w))
    assert len(stems) == 416 and len(seen) == 1664
    for panel in panels[1:]:
        for n, four in enumerate(panel):
            assert {w[-1] for w in four} == set(p.prev.ENDS[3 - n // 24])
    for shift in (1, 2, 3):
        s = p.Study(shift)
        assert s.samples()[1:] == panels[1:]
        assert s.metadata(0)["pairs"][0] == panels[1][::3]


def test_shared_vector_gate_gain_and_routes_are_separable():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_injection_gpu as g

    x = torch.arange(64 * 3 * 8).reshape(-1, 8).float()
    ids = x.long() % 256
    args = x, ids, x * 0.001
    for original, modified in zip(args, g.injection_dispatch(args), strict=True):
        assert modified.shape == original.shape
        for i in range(16):
            where = 0 if i in (1, 5) else i
            assert modified.reshape(16, 4, 3, 8)[i, :, -1].equal(
                original.reshape(16, 4, 3, 8)[where, :, -1]
            )
    for name in ("target", "control"):
        for path, active in {
            "fixed": "",
            "routed": "",
            "gain": "gain",
            "shared": "shared gate",
            "live": "shared gate gain",
            "value": "shared",
        }.items():
            i = p.I[name + "." + path]
            for key in ("shared", "gate", "gain"):
                assert (i not in g.HELD[key]) == (key in active.split())
