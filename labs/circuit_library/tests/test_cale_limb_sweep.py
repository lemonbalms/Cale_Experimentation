"""A known linear causal model with a different transport weight in every layer."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import limb_sweep as a


def test_crossing_schedules_select_the_intended_set_of_layers():
    x = torch.zeros(1, 94, 1)
    y = x.clone()
    y[:, 55] = 1
    s = {"l": x, "u1": y, "undo.l": x.clone(), "undo.u1": y.clone()}
    for layer in a.sweep.LAYERS:
        for v in s.values():
            v[:, 93] += layer * v[:, 55]
        a.boundary(s, layer)
    total = sum(a.sweep.LAYERS)
    assert s["u1"][0, 93] == total
    for layer in a.sweep.LAYERS:
        through = sum(range(25, layer + 1))
        for key, value in (
            ("until", through),
            ("after", total - through),
            ("only", layer),
            ("skip", total - layer),
        ):
            assert s[f"{key}.{layer}"][0, 93] == value
    assert set(s) == set(a.sweep.KEYS)


def test_earlier_states_must_not_read_the_suffix():
    x = torch.zeros(1, 94, 1)
    y = x.clone()
    y[:, 54] += 1
    with pytest.raises(ValueError, match="earlier"):
        a.interchange(x, y)
