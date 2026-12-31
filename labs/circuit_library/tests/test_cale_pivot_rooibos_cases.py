import numpy as np

from experiments.cale import pivot_rooibos_cases as c

WIN = [4, 1, 2, 4, 33, 35, 4, 2]
LOSS = [1, 3, 3, 1, 35, 33, 3, 1]
TIE = [3, 3, 3, 3, 33, 35, 3, 3]
DRAWS = np.array([[2, 0], [0, 2], [1, 1]])


def fixture():
    rows = []
    for n in range(16):
        arm = dict.fromkeys(c.p.SCORES, WIN)
        arm["p7"] = TIE if n < 10 else WIN
        arm["p23"] = LOSS if n < 4 else WIN
        arm["p14"] = LOSS if n < 8 else WIN
        arm["u31"] = LOSS if n < 9 else WIN
        arm["u1"] = LOSS if n >= 6 else WIN
        arm["putinput14"] = LOSS
        rows.append((n // 8, WIN, 1, arm))
    return rows


def test_intersections_are_by_prompt_and_loss_threshold_is_per_panel():
    rows = fixture()
    r = c.score(rows, DRAWS)
    assert r["loss_sets"] == {"37+36": 6, "37+36+35": 3, "37+35": 1, "35": 6}
    assert r["layers"]["37"]["gains"] == {"14": 6, "23": 2}
    assert r["layers"]["37"]["overlap"] == 2
    assert r["layers"]["37"]["rates"]["14"]["draws"] == 3
    assert r["layers"]["37"]["pass"]
    assert not r["layers"]["36"]["pass"]
    assert r["layers"]["35"]["pass"]
    rows[-1][-1]["p23"] = TIE
    assert not c.score(rows, DRAWS)["layers"]["37"]["pass"]


def test_no_losses_no_rate_and_no_recovery_claim():
    rows = fixture()
    for _, _, _, a in rows:
        a["p7"] = WIN
    r = c.recovery(rows, DRAWS, "37")
    assert not r["pass"] and r["rates"]["14"] == {"ci": None, "draws": 0}
