"""Check interaction sign, cancellation, correction budget and direction."""

import numpy as np

from experiments.cale import locus_followup as follow


def test_an_additive_loss_is_not_an_interaction():
    z = {k: np.zeros((6, 96)) for k in follow.p.WEIGHTS}
    for col in (2, 3):
        z["clean"][col] = 2
        for key, values in z.items():
            if ".only" in key or ".keep" in key:
                values[col] = 1
    cut = {k: {"choice": np.ones(96), "margin": np.ones(96)} for k in follow.p.PATHS}
    terms = follow.contrasts(z, cut)
    assert all((v == 0).all() for v, _ in terms.values())
    z["erase.keep55"][2] += 1
    cut["key"]["choice"] *= -1
    cut["key"]["margin"] -= 3
    terms = follow.contrasts(z, cut)
    assert len(terms) == 16
    for k, (value, _) in terms.items():
        assert np.all(
            value
            == (3 if k.startswith("key.margin") else 0 if k.startswith("gap") else 1)
        )
