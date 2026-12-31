import json
from types import SimpleNamespace

import pytest

from experiments.cale import pivot_pairgap as p


def test_separate_replay_and_confirmation_inputs():
    assert p.spec() == json.loads((p.ROOT / "pivot-pairgap-inputs.json").read_bytes())
    tokens = json.loads((p.ROOT / "pivot-pairgap-tokens.json").read_bytes())
    assert len(tokens) == 2 and len({t for row in tokens for t in row}) == 6
    assert len(p.stems()) == len(set(p.stems())) == 768
    seen = {frozenset(a) for s in p.stems() for a in p.old.panels(s)}
    assert len(seen) == 3840 and seen.isdisjoint(p.used()[2])
    assert p.ROWS == p.old.ROWS[1:37] and len(set(p.ARMS)) == 48
    assert p.CALLS[38:] == (648, 1800)
    for j in range(3):
        for n in range(36):
            assert p.labels(j, n, False) == p.old.labels(j, n + 1)
            assert all(32 not in row for row in p.labels(j, n, True))


def test_nonadditive_hidden_state_is_not_assumed_to_be_a_wrong_choice():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_pairgap_gpu as a

    x = t.arange(4096).view(1, 32, 128).bfloat16()
    old = x.clone()
    u, v, w, z = a.masks(x)
    assert x.equal(old) and a.add(v, w, u).equal(z)
    assert z[:, :2].equal(x[:, :2]) and not z[:, 2:4].any() and z[:, 4:].equal(x[:, 4:])
    rows = [{"z": t.tensor([[1.0], [1.0]]) + m} for m in (0, 2, 3, 5)]
    rows[-1]["z"][0] += 0.5
    log = {}
    a.record(log, "k", rows, ("z",))
    assert log["k"] == [[30.25, 0.25], [25, 0]]
    pred = a.predict(rows, "z")
    assert pred[0] != rows[-1]["z"][0] and (pred > 0).all()


def test_true_single_rank_replay_and_eighth_rank_changes():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_pairgap_gpu as a

    with t.inference_mode(), t.random.fork_rng(devices=[]):
        t.set_num_threads(1)
        t.manual_seed(2027)

        def rnd(*dims):
            return t.randn(*dims).bfloat16()

        ex = SimpleNamespace(gu=rnd(256, 6, 4), down=rnd(256, 4, 3))
        ids = t.arange(8).expand(64, 8).clone()
        weights = t.full((64, 8), 0.125)
        terms = {
            k: {
                "x": rnd(64, 4),
                "res": rnd(64, 8),
                "shared": rnd(64, 4),
                "gain": rnd(64, 2),
                "ids": ids.clone(),
            }
            for k in p.old.TERMS
        }
        mixed = {
            k: a.g.combine(terms, p.old.RULES["heads"], k) for k in ("res", "gain")
        }
        mixed.update(ids=ids, w=weights)
        terms["h2"]["ids"][1:, 7] = 11
        terms["h3"]["ids"][2:, 7] = 20
        terms["9"]["ids"][3:, 5] = 23
        out, changes = a.expert_paths(ex, terms, mixed)
        assert changes.sum((1, 2))[:4].tolist() == [0, 1, 2, 3]
        assert changes[:, :, 7].sum(1)[:4].tolist() == [0, 1, 2, 2]
        assert all(x[0].equal(out["member"][0]) for x in out.values())
        assert all(
            out[k][1].equal(out["member"][1]) for k in ("one.h2.7", "term", "sumExit")
        )
        for k in p.old.SLOTS:
            rows = {}
            for name, e in terms.items():
                idx = e["ids"]
                if name == k.split(".")[0]:
                    goal = a.routes.crossed(idx, ids)[0]
                    idx = a.routes.toggle(idx, goal, int(k[-1]))[0]
                rows[name] = a.g.tally.fixed(ex, e["x"], idx, weights)
            agg = sum(
                rows[q].double() * c for q, c in p.old.RULES["heads"].items()
            ).bfloat16()
            base = a.g.combine(terms, p.old.RULES["heads"], "shared")
            assert out["one." + k].equal(
                mixed["res"] + a.g.product(agg + base, mixed["gain"])
            )
