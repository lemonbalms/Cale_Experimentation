"""Check intervention signs, factorial interactions and downstream decisions."""

import numpy as np

from experiments.cale import pivot_larch_report as r


def test_direct_and_attention_values_keep_their_separate_signs():
    data = r.data
    scores = np.zeros((96, 2, len(data.NAMES), 3))
    for i, key in enumerate(data.NAMES):
        if key in r.p.NAMES:
            z, m = map(int, key[1:].split(".m"))
            scores[:, :, i, 0] = (
                int(z & 1) + 2 * int(m & 1) - int(m & 2) / 2 + 4 * int(m & 4) / 4
            )
    zero = np.zeros((96, 2, 3))
    effects, scales, _, _ = r.e.effects(scores, zero, zero)
    expected = {
        "carry": 6,
        "z0.total": 5,
        "z3.direct.alone": 6,
        "z3.attention.last": -1,
        "z0.share.value.direct": 2,
        "z3.share.gain.direct": 4,
        "z3.share.gain.attention": 0,
        "z0.value.alone": 1,
        "z0.value.gain": -3,
        "skip0": 1,
        "z0.interaction": 0,
    }
    for k, v in expected.items():
        assert (effects[k][:, 1, 0] == v * scales.get(k, 1)).all(), k


def test_three_way_product_interaction_is_shared():
    cells = np.zeros((8, 96))
    cells[-1] = 3
    values = r.e.shares(cells, r.p.EXPERT)
    for v in values.values():
        assert (v == 6).all()


def test_two_bases_and_four_wordings_are_required():
    rows = []
    for _ in range(4):
        verdict = {}
        for z in (0, 3):
            for name in (
                "total",
                "direct.alone",
                "direct.last",
                "attention.alone",
                "attention.last",
                "value.alone",
                "value.last",
                "gain.alone",
                "gain.last",
                "direct.attention",
                "value.gain",
            ):
                verdict[f"z{z}." + name] = {
                    "positive": True,
                    "negative": False,
                    "down.positive": True,
                }
        rows.append({"verdict": verdict})
    assert r.decisions(rows)["routes"]["direct.downstream"]
    rows[2]["verdict"]["z0.total"]["down.positive"] = False
    assert r.decisions(rows)["routes"]["direct.dominant"]
    assert not r.decisions(rows)["routes"]["direct.downstream"]
    rows[1]["verdict"]["z3.direct.last"]["positive"] = False
    assert not r.decisions(rows)["routes"]["direct"]


def test_twenty_unreversed_events_do_not_suffice():
    signs = np.zeros((4, 24))
    signs[:, :5] = 1
    assert not r.e.sign(signs.ravel())["pass"]
    signs[2, 5] = 1
    assert r.e.sign(signs.ravel())["pass"]
    signs[0, :] = 0
    signs[1, :12] = 1
    assert not r.e.sign(signs.ravel())["pass"]
