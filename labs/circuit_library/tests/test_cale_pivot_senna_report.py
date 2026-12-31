import json
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_senna_report as r


def test_ties_quarter_majority_and_absolute_controls():
    raw = np.zeros((96, 5))
    raw[:, 0] = -1
    good = r.contrast(raw)
    assert good["passed"] and good["tests"][0]["p"] == 2**-96
    raw[:24, 1] = 1
    loss = r.contrast(raw)
    assert not loss["passed"] and loss["tests"][1]["ties"] == 24
    raw[:, 1] = -1.5
    assert not r.contrast(raw)["passed"]
    raw[:, 1] = 2
    assert not r.contrast(raw)["passed"]
    raw[0, 1] = np.nan
    with pytest.raises(ValueError, match="paired differences"):
        r.contrast(raw)


def test_mismatched_control_in_one_worker_is_not_pooled_away():
    grams = np.repeat(np.eye(5)[None], 3, 0)
    assert r.geometry(grams)["matched"]
    grams[1, 4, 4] = 1.11
    assert not r.geometry(grams)["matched"]
    grams[1, 4, 4] = 1
    grams[0, 0, 1] = grams[0, 1, 0] = 0.051
    assert not r.geometry(grams)["matched"]
    grams[0, 0, 1] = 0.05
    with pytest.raises(ValueError, match="gram"):
        r.geometry(grams)


def test_placement_and_worker_order_affect_quarters():
    a = np.arange(192 * 5 * 8).reshape(96, 2, 5, 8)
    workers = [a[j::3].transpose(2, 0, 1, 3).reshape(5, 64, 8) for j in range(3)]
    for z in [0, 1]:
        np.testing.assert_array_equal(r.prior.interleave(workers, z), a[:, z])


def test_substitution_restoration_and_streams_cannot_be_interchanged():
    assert r.PAIRS == {
        "put": ("put", "base"),
        "putOnly": ("put14", "base"),
        "putNeed": ("put", "put23"),
        "drop": ("full", "omit"),
        "dropOnly": ("drop14", "omit"),
        "dropNeed": ("full", "drop23"),
    }
    x = np.zeros((96, 8))
    x[:, 6] = 1
    y = x.copy()
    y[:, 0] = 1
    y[0, 7] = 1
    assert r.transitions(x, y) == {"wins": 95, "lost": 0, "gained": 95, "ties": 1}


@pytest.mark.skipif(
    not (r.p.ROOT / "pivot-senna.json").exists(), reason="local measurements only"
)
def test_rebuild_ranking_and_every_signed_test_from_native_worker_order():
    root = r.p.ROOT
    doc = json.loads((root / "pivot-senna.json").read_bytes())
    path = root / "pivot-625"
    sources = [
        json.loads((path / f"prefix-{j}.json").read_bytes())["rows"] for j in range(3)
    ]
    traces = [
        json.loads((path / f"trace-{j}.json").read_bytes())["rows"] for j in range(3)
    ]
    assert len(doc["rows"]) == 24
    ranked = []
    # Rebuild the three-worker projection using normalized dot products.
    for i in range(24):
        for z in range(2):
            grid = np.concatenate(
                [np.asarray(s[i]["alpha"])[:, z::2] for s in sources], 1
            )
            x = grid[-1]
            put, without, prefix = np.split(grid[:-2], 3)
            val = np.stack([a @ x / (x @ x) for a in [put, x - without, prefix]])
            np.testing.assert_allclose(val, doc["ratios"][i][z], rtol=0, atol=1e-12)
            if i in (0, 1, 6, 7):
                ranked.extend(val[:2])
    best = np.min(ranked, 0).argmax()
    assert doc["winner"] == r.p.WRITES[best]

    for entry in doc["rows"]:
        i, z = entry["row"] - 12, entry["placement"]

        def gap(scores):
            return scores[0] - scores[1]

        for name, table in entry["contrasts"].items():
            end, start = r.PAIRS[name]
            shifts = []
            for n in range(96):
                row = traces[n % 3][i]
                at = 2 * (n // 3) + z
                shifts.append(
                    [
                        gap(row["arms"][a][end][at])
                        - gap(
                            (
                                row["baseline"]
                                if start == "base"
                                else row["arms"][a][start]
                            )[at]
                        )
                        for a in r.p.ARMS
                    ]
                )
            delta = np.array(shifts)
            np.testing.assert_allclose(
                delta.mean(0), table["means"], rtol=0, atol=1e-12
            )
            for arm, test in enumerate(table["tests"]):
                effect = -delta[:, 0] - (abs(delta[:, arm]) if arm else 0)
                wins = int((effect > 0).sum())
                loss = int((effect < 0).sum())
                assert test["positive"] == wins and test["negative"] == loss
                assert test["p"] == sum(
                    comb(wins + loss, k) for k in range(loss + 1)
                ) / 2 ** (wins + loss)
                quarters = [int(sum(np.sign(v))) for v in np.split(effect, 4)]
                assert test["quarters"] == quarters and test["passed"] == bool(
                    test["p"] < 0.025 / 65536
                    and min(quarters) > 0
                    and effect.mean() > 0
                )
    assert doc == r.audit()
