import numpy as np
import pytest

from experiments.cale import crossing_data as data
from experiments.cale import crossing_stats as s


def test_paired_map_and_common_destination_differ_by_design():
    assert s.DEST.tolist() == [[1, 0], [2, 3], [3, 2]]
    # Only B to C succeeds, never A to either target. Control all ties.
    zeros = np.zeros((3, 96, 2, 2, 4))
    x = zeros.copy()
    x[2, :, 0, 1, 2] = 12
    z = {"clean": s.targets(zeros)}
    for k in s.p.EDITS:
        for pos in s.p.POSITIONS:
            z[k + "." + pos] = s.targets(x if k == "write" and pos == "all" else zeros)
    terms, scale = s.comparisons(z)
    assert len(terms) == 106
    for test, wanted in (
        ("shared.map.DCBA", 1),
        ("shared.map.CDAB", 0),
        ("shared.target.C", 1),
        ("shared.target.D", 0),
        ("source.all.clean", 0.5),
        ("slot.all.sham2", 0.5),
        ("route.all-only55.sham1", 0.5),
        ("route.only55-keep55.zero", 0),
    ):
        for metric, factor in (("choice", 1), ("margin", 12)):
            key = test + "." + metric
            values = terms[key][0]
            assert np.all(values / scale[key] == wanted * factor)
    assert s.summarize(s.targets(x))["choice"][2] == [[0, 96], [0, 0]]


def test_native_ties_and_corrupt_scores_cannot_pass():
    labels = np.tile([0, 1, 0, 1], (96, 1))
    assert not data.gate(np.zeros((96, 4, 4)), labels)["pass"]
    with pytest.raises(ValueError, match="score shape"):
        data.scores([[0, 0, 1, np.nan]], 1)
    assert [len(set(data.tags(w))) for w in ("full", "position")] == [10, 28]


def test_paired_locus_splice_removes_hook_after_exception():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from experiments.cale import crossing_ops as ops

    a = torch.nn.Identity()
    b = torch.nn.Linear(1, 1, bias=False)
    b.weight.data.fill_(2)
    layer = SimpleNamespace(self_attn=SimpleNamespace(v_proj=a))
    x = torch.ones(1, 94, 1)
    copies = {"swap.write": b}
    for tag, sites in (
        ("only55", [55]),
        ("only62", [62]),
        ("all", list(range(94))),
        ("keep55", [i for i in range(94) if i != 55]),
        ("swap_all", list(range(94))),
    ):
        with ops.replace(layer, copies, "swap.write." + tag, 1):
            actual = layer.self_attn.v_proj(x)
            assert (actual[0, :, 0] == 2).nonzero().flatten().tolist() == sites
        assert layer.self_attn.v_proj is a and torch.equal(a(x), x)
    with (
        pytest.raises(RuntimeError),
        ops.replace(layer, copies, "swap.write.only55", 1),
    ):
        raise RuntimeError
    assert not a._forward_hooks
