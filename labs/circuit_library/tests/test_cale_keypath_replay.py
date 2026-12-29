"""Keep the prior control grid frozen across implementations."""

from copy import deepcopy

import pytest

from experiments.cale import keypath_replay as p


def test_exact_replay_rejects_any_score_or_identity_change():
    assert set(p.PATHS) == set(p.old.READS)
    ref = p.reference(p.ROOT, next(iter(p.PANELS)), 2)
    row = deepcopy(ref)
    row.update(rules=p.lab_plan.digest(p.RULES), source=p.lab_plan.digest(ref))
    p.validate(row, ref)
    with pytest.raises(ValueError, match="identity"):
        p.validate(row | {"blocks": row["blocks"][::-1]}, ref)
    row["scores"][0]["cut.read.0bv"][3] += 1 / 8192
    with pytest.raises(ValueError, match="240 scores"):
        p.validate(row, ref)
