import json

import numpy as np
import pytest

from experiments.cale import pivot_arrival_report as r

p = r.p


def test_exact_signs_count_lists_and_do_not_average_away_a_failed_cohort():
    a = np.zeros(768)
    a[:9] = 1
    a[384:392] = 1
    assert not r.sign(a)["supported"]
    a[392] = 1
    assert r.sign(a)["pass"] and r.sign(a)["p"] == 2**-18
    a[575:581] = -1
    a[:150] = 4
    assert r.sign(a)["p"] < 0.025 / p.FAMILY and not r.sign(a)["pass"]
    with pytest.raises(ValueError):
        r.sign(a[:192])


def test_missed_and_added_choices_partition_without_double_counting():
    x = np.array([1, 1, 1, 1, 1, -1, 1])
    y = np.array([2, 2, 2, 1, -1, 2, 1])
    f = np.array([2, 2, 3, 2, 2, 2, -1])
    b = np.array([1, -1, 1, 3, 1, 3, 1])
    z = r.events(x, y, f, b)
    assert {k: np.where(mask)[0].tolist() for k, mask in z.items()} == {
        "move": [0, 1, 2],
        "hit": [0],
        "missTie": [1],
        "missStrict": [2],
        "extra": [3, 4, 5],
        "extraTie": [4, 5],
        "extraStable": [3],
        "mismatch": [1, 2, 3, 4, 5, 6],
    }


def test_all_paths_with_synthetic_frozen_and_live_replay(monkeypatch):
    # Donor is wrong on one out of 24 lists. Only the third bit transmits it.
    shape = (2, len(p.ARMS), 768, 2, 2, 2, 2, 9)
    y = np.empty(shape, dtype=np.float32)
    y[:] = [2, 0, 0, 1, 2, 2, 0, 0, 1]
    hi = y[:, 0].copy()
    hi[:, ::24] = [0, 2, 1, 2, 3, 2, 1, 2, 1]
    low = y[:, 0].copy()
    for a, b in p.PAIRS.values():
        y[:, p.ARMS.index(b)] = hi
        for k in p.MODES:
            swap = k in ("m11", "m27", "m31", "prefix") or bool(p.PARTS.get(k, 0) & 4)
            y[:, p.ARMS.index(k + "." + a)] = hi if swap else low
            y[:, p.ARMS.index(k + "." + b)] = low if swap else hi
    monkeypatch.setattr(p, "spec", dict)
    doc = r.summary(y, [], np.ones((4, 768)))
    assert doc["eligible"] and doc["testCount"] == 1182
    assert doc["moves"] == [2048, 32] and set(doc["blocks"]) == {4, 5, 12}
    assert "m11>m7" in doc["common"] and "m11" in doc["exact"]
    assert doc["choice"]["m11>m7"]["positive"] == 32
    assert doc["choice"]["m11>m7"]["difference"] == 2048
    assert doc["choice"]["m11>m7"]["p"] == 2**-32
    assert doc["cells"]["1n"]["near"]["contrast"]["scores"]["m3"]["value"] == -3
    assert doc["cells"]["1n"]["near"]["forward"]["marginal"] == pytest.approx(
        [0, 0, 1, 0]
    )
    r.verify.audit(y[:, :, :192])
    y[:, p.ARMS.index("m11.native"), 0] = low[:, 0]
    with pytest.raises(ValueError, match="independent write replay"):
        r.verify.audit(y[:, :, :192])


def test_recount_unordered_lists_from_all_twelve_shards():
    src = p.ROOT / "pivot-arrival.json"
    if not src.exists():
        pytest.skip("requires all private arrival measurements")
    doc = json.loads(src.read_bytes())
    names = (
        "m3",
        "m7",
        "m11",
        "rot11",
        "m27",
        "m31",
        "carry",
        "prefix",
        "w3",
        "w12",
        "w5",
        "w10",
    )
    out = {k: np.zeros((768, 5), dtype=int) for k in names}

    def best(score):
        return score[3] if score[5] > score[6] else None

    for c in range(4):
        for j in range(3):
            data = json.loads((p.ROOT / f"pivot-821/chain-{c}-{j}.json").read_bytes())
            for (_, t), row in zip(p.ROWS, data["rows"], strict=True):
                bank = dict(zip(p.ARMS, row["scores"], strict=True))
                for low, high in p.PAIRS.values():
                    for i in range(64):
                        x, y = best(bank[low][i]), best(bank[high][i])
                        move = None not in (x, y) and x != y
                        stem = 192 * c + 96 * (t // 12) + 3 * (i // 2) + j
                        for k in names:
                            u, v = (
                                best(bank[k + "." + low][i]),
                                best(bank[k + "." + high][i]),
                            )
                            hit = move and (u, v) == (y, x)
                            added = not move and any(
                                s is not None and z is not None and z != s
                                for s, z in ((x, u), (y, v))
                            )
                            out[k][stem] += [
                                move,
                                hit,
                                added,
                                move and not hit and None in (u, v),
                                (u, v) != (y, x),
                            ]
    for k in names:
        a = out[k]
        assert [a[:, 0].sum(), np.count_nonzero(a[:, 0])] == doc["moves"]
        metrics = ("move", "hit", "extra", "missTie", "mismatch")
        assert a.sum(0).tolist() == [
            sum(q["choice"]["rows"][k][m] for q in doc["cells"].values())
            for m in metrics
        ]
    for key, (a, b) in r.EDGES.items():
        if a in out and b in out:
            diff = out[a][:, 1] - out[a][:, 2] - out[b][:, 1] + out[b][:, 2]
            rep = doc["choice"][key]
            assert [int((diff > 0).sum()), int((diff < 0).sum()), int(diff.sum())] == [
                rep[k] for k in ("positive", "negative", "difference")
            ]
