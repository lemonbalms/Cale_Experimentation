import numpy as np

from experiments.cale import shelf_report as r


def test_pair_ranking_does_not_confuse_yes_bias_with_verification():
    z = np.zeros((96, 3, 6))
    z[:, 0, 2] = 2
    z[:, 1, 4] = 5
    z[:, 2, 4] = 4
    x = r.describe(r.outcomes(z, np.full(96, 2)))
    assert x["choice"]["wins"] == x["verify"]["wins"] == 96
    assert x["both"]["wins"] == 0 and x["reject"]["wins"] == 0
    z[:, 2, 4] = 5
    z[:, 0, 1] = 2
    x = r.describe(r.outcomes(z, np.full(96, 2)))
    assert x["verify"]["ties"] == x["choice"]["ties"] == 96
    assert x["choice"]["wins"] == 0


def test_matched_controls_cannot_be_omitted():
    q = np.zeros((96, 3, 6))
    q[:, 0, 0] = 1
    q[:, 1, 4] = 1
    q[:, 2, 5] = 1
    scores = dict.fromkeys(r.ARMS, q)
    scores["code.candidate"] = -q
    decisions = r.domain("code", scores, np.zeros(96, int))
    assert decisions["tests"]["code"]["verify"]["signal"]
    scores["code.control"] = -q
    decisions = r.domain("code", scores, np.zeros(96, int))
    assert not decisions["tests"]["code"]["verify"]["signal"]
    assert not decisions["tests"]["code"]["choice"]["signal"]


def test_geography_clusters_pairs_of_questions_and_gates_test_halves():
    a = np.ones(96)
    assert r.contrast(a, -a, True)["discordant"] == [48, 0]
    assert not r.contrast(a, np.r_[-a[:48], a[:48]], False)["pass"]
    assert r.contrast(a, a, False)["one_sided"] == 1.0
