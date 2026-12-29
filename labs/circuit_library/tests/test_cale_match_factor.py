"""The same complete donor can give different predictions for partial transfers."""

import numpy as np

from experiments.cale import match_factor as f
from experiments.cale import match_plan as p
from experiments.cale import preflight


def signals(choice, intensity=1.0):
    shape = (96, 2, 16)
    return {
        "choice": np.full(shape, choice, dtype=float),
        "margin": np.full(shape, intensity * choice, dtype=float),
        "win": np.full(shape, {1: 1, -1: 0, 0: 4}[choice]),
    }


def ideal():
    a, b, c = signals(-1), signals(1), signals(1, 2)
    result = {}
    for m in p.MODES:
        donor, site = m.split("-")
        x = dict.fromkeys(p.ARMS, a)
        x["base"] = a
        x["donor"] = {"pair": a, "outside": a, "letter": b, "number": c}[donor]
        if donor == "pair" and site != "both":
            v = b if site == "tag" else c
            for key in ("edit", "keep", "near", "block.n0", "block.n1", "rescue"):
                x[key] = v
        result[m] = x
    return result


def test_hybrid_prediction_can_pass_while_whole_donor_copy_fails():
    z = ideal()
    obj = f.evaluate(z)
    primary = {
        k: {"primary": True, "route": True} for k in ("letter-tag", "number-digits")
    }
    vote = f.verdict(obj, primary, f.report.VIEWS)
    assert all(vote.values())
    assert obj["counts"]["edit"]["partial"] == 3072
    assert obj["counts"]["edit"]["whole"] == 0
    assert obj["counts"]["tag"]["edit"]["pair_error"] == 2
    primary["letter-tag"]["route"] = False
    vote = f.verdict(obj, primary, f.report.VIEWS)
    assert vote["choice"] and not vote["path"]


def test_correct_single_choices_do_not_imply_score_profile():
    z = ideal()
    z["pair-tag"]["edit"] = z["number-tag"]["donor"]
    terms, _ = f.single_terms(z, "tag")
    assert (terms["primary.favors_rival.choice"] > 0).all()
    assert (terms["profile.edit"] < 0).all()


def test_no_switch_or_tie_cannot_pass_as_partial_recombination():
    z = ideal()
    z["pair-tag"]["edit"] = z["pair-tag"]["base"]
    z["pair-digits"]["edit"] = z["pair-digits"]["base"]
    assert f.pattern(z, "edit")["whole"].sum() == 3072
    z["pair-digits"]["edit"] = signals(0)
    assert all(not x.any() for x in f.pattern(z, "edit").values())


def test_simultaneous_patterns_must_beat_matched_directions():
    z = ideal()
    for s in p.SITES:
        v = z["pair-" + s]
        v["edit.n0"] = v["edit"]
    tests, counts = f.combined(z, "edit")
    assert counts["n0"] == counts["partial"]
    assert not tests["patterns.n0"].any()
    assert not tests["interaction.n0.margin"].any()


def test_original_hypothesis_is_preserved():
    assert f.PLAN == preflight.read(p.ROOT / "match-factor-plan.json")
    rows = p.generate(280320)
    y = p.predictions(rows)
    assert y["winner"]["pair-tag"] == y["truth"]
    assert all(
        rows[i ^ 1]["prompt_gold"] == rows[i ^ 2]["prompt_gold"] != y["truth"][i]
        for i in range(len(rows))
    )
