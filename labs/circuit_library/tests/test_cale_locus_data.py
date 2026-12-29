"""Check identity errors before the intervention grid."""

from copy import deepcopy

import pytest

from experiments.cale import locus_data as d


def test_exact_pilot_and_complete_scores_are_required():
    p = d.p.previous()
    for key in ("weight", "patch", "spaces"):
        info = deepcopy(p["basis"])
        info["31"][key] = "changed"
        with pytest.raises(ValueError, match="control"):
            d.verify_matrix(info, p)
    scores = {key: [0, 1, 2, 3] for key in d.readmap.CONDITIONS}
    d.verify_scores(scores, d.readmap.CONDITIONS)
    for bad in (
        {"0": [1, 2, 3]},
        {"1": [0, 1, 2, float("nan")]},
        {"new": [0, 1, 2, 3]},
    ):
        with pytest.raises(ValueError):
            d.verify_scores(scores | bad, d.readmap.CONDITIONS)


def test_input_digests_bind_new_prompts():
    for seed in d.p.SEEDS:
        entry = d.inputs()[str(seed)]
        assert entry == d.p.contract(seed, d.p.generate(seed), entry["input"])
