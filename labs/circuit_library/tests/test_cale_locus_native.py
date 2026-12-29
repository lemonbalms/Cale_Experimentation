"""All four panels and all endpoint scores are required for causal inference."""

from copy import deepcopy

import pytest

from experiments.cale import locus_data as d


def test_rebuild_all_pre_intervention_results():
    raw = d.main(d.p.ROOT)
    assert raw == d.preflight.read(d.p.ROOT / "locus-native.json")
    assert raw["eligible"] and d.lab_plan.digest(raw) == d.NATIVE_HASH
    assert len(raw["hashes"]) == 12 and all(
        min(t["prefix"]) == 96 for t in raw["groups"].values()
    )


def test_reject_partial_or_incorrect_reconstructions():
    z = {c: [1, 0, 0, 0] for c in d.readmap.CONDITIONS}
    baseline = {"scores": z, "prefix": [0] * 4}
    row = {
        "weights": {k: deepcopy(z) for k in d.p.WEIGHTS},
        "paths": {m: {k: [1, 0, 0, 0] for k in d.p.PATHS} for m in d.p.MODES},
        "diagnostics": {
            m: {
                c: {"controls": [[1, 0], [1, 0]], "magnitude": 1}
                for c in d.p.COMPONENTS
            }
            for m in d.p.MODES
        },
    }
    d.replay(row, baseline)
    for tag in ("restore", "clean", "undo_all", "swap_all"):
        bad = deepcopy(row)
        bad["weights"][tag]["3"][1] += 1
        with pytest.raises(ValueError, match="matrix replay"):
            d.replay(bad, baseline)
    for tag in ("full", "undo"):
        bad = deepcopy(row)
        bad["paths"]["cut"][tag][0] += 1
        with pytest.raises(ValueError, match="component replay"):
            d.replay(bad, baseline)
    bad = deepcopy(row)
    bad["diagnostics"]["pass"]["interaction"]["controls"][1][0] = 1.1
    with pytest.raises(ValueError, match="rotat"):
        d.replay(bad, baseline)
