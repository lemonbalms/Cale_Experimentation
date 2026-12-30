import numpy as np

from experiments.cale import pivot_strand_report as r


def test_exact_tail_and_block_direction_are_both_needed():
    a = np.ones(96, bool)
    b = ~a
    assert r.sign(a, b, 8192)["p"] == 2**-96
    assert r.sign(a, b, 8192)["pass"]
    a[:24] = False
    assert not r.sign(a, b, 8192)["pass"]


def test_correct_rescue_and_first_question_are_independent_gates():
    p = r.p
    first, last = {}, {}
    for k in p.ARMS:
        move = k in ("1", "15", "back1.plus", "back1.minus")
        first[k] = {"T": np.zeros((96, 2), bool), "C": np.ones((96, 2), bool)}
        last[k] = {"T": np.full((96, 2), move), "C": np.full((96, 2), not move)}
    controls = dict.fromkeys(p.CONTROLS, True)

    def run():
        main, _ = r.tests((first, last), 0, p)
        return r.decide(main, controls, True, first, 0, p)

    assert run()["1"]["pass"]
    controls["back1"] = False
    assert not run()["1"]["pass"]
    controls["back1"] = True
    first["1"]["C"][:5] = False
    assert not run()["1"]["pass"]
    first["1"]["C"][:5] = True
    last["14"]["C"][:] = False
    assert not run()["1"]["pass"]
    controls["15"] = False
    assert not run()["1"]["forward"]
