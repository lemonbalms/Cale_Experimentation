"""Recompute all contrasts, transfer and choices independently of the reducer."""

import json
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_portage_report as g

p = g.p


def test_duplicates_and_archived_reverse_are_checked():
    ids = np.tile([52, 34, 35], (64, 1))
    row = {
        "ids": ids.tolist(),
        "nativeHash": "a" * 64,
        "scores": np.tile([8, 7, 6, 52, 34, 8, 7, 0, 1, 8, 7], (8, 64, 1)),
    }
    g.scores(row, ids)
    row["scores"][0, 1, 9] = 6
    with pytest.raises(ValueError):
        g.scores(row, ids)
    src = np.zeros((len(p.p.ARMS), 64, 13))
    cur = np.zeros((8, 64, 11))
    g.compare(cur, src)
    src[p.p.ARMS.index("same.swap"), 0, 10] = 1
    with pytest.raises(ValueError, match="replay"):
        g.compare(cur, src)


def test_zero_target_does_not_support_recovery_and_quarter_failure_excludes():
    x = {k: np.zeros(192) for k in p.ARMS}
    dt = g.measure(x, x["mean"], "site", np.ones((3, 192)))
    assert not dt["pass"] and dt["values"]["only60"]["value"] is None
    a = np.tile([8, 7, 6, 52, 34, 8, 7, 0, 1, 8, 7], (192, 1))
    assert g.eligible(a)["pass"]
    a[:8] = [7, 8, 6, 34, 52, 8, 7, 1, 1, 7, 8]
    assert not g.eligible(a)["pass"]
    out = g.outcome(np.tile(a[8], (192, 1)), None, a)
    assert out["lostU"] == out["lost"] == 8 and out["gained"] == 0


def audit(t, x):
    # Keep powers of two exact above the machine integer range.
    n = int(np.count_nonzero(x))
    pos = int(np.count_nonzero(x > 0))
    prob = sum(comb(n, j) for j in range(n - pos + 1)) / 2**n
    assert t["positive"] == pos and t["negative"] == n - pos
    assert t["p"] == pytest.approx(prob, rel=1e-9, abs=0)
    means = [x[:96].mean(), x[96:].mean()]
    np.testing.assert_allclose(t["means"], means, atol=1e-10)
    assert t["pass"] == bool(min(means) > 0 and prob < 0.025 / 4096)


def test_archives_all_records_and_every_contrast():
    file = p.ROOT / "pivot-portage.json"
    if not file.exists():
        pytest.skip("reproduce portage first")
    doc = json.loads(file.read_bytes())
    rows = doc["rows"]
    data = np.full((16, 8, 192, 11), np.nan)
    for j in range(3):
        old = json.loads((p.ROOT / f"pivot-745/chain-{j}.json").read_bytes())["rows"]
        new = json.loads((p.ROOT / f"pivot-753/chain-{j}.json").read_bytes())["rows"]
        for i, q in enumerate([36, 37, 44, 45, 52, 53, 60, 61]):
            a, b = old[4 + q], new[i]
            assert a["nativeHash"] == b["nativeHash"] and a["ids"] == b["ids"]
            np.testing.assert_array_equal(
                np.array(a["scores"])[[0, 23, 24, 25, 26], :, :11],
                np.array(b["scores"])[[0, 1, 4, 5, 6]],
            )
        for i, row in enumerate(new[8:]):
            data[i, :, j::3] = row["scores"]
    assert np.isfinite(data).all()
    count = 0
    for i, (z, row) in enumerate(zip(data, rows, strict=True)):
        wins = z[..., 0] > z[..., 6]
        flat = wins[0].reshape(2, 4, 24)
        q = row["accuracy"]
        assert flat.sum(2).tolist() == q["quarter"]
        lead = z[0, :, 0] - np.where(z[0, :, 0] == z[0, :, 5], z[0, :, 6], z[0, :, 5])
        assert q["pass"] == bool(
            flat.sum((1, 2)).min() >= 80
            and flat.sum(2).min() >= 17
            and lead.reshape(8, 24).mean(1).min() > 0
        )
        best = np.where(z[..., 5] == z[..., 6], -1, z[..., 3])
        for a, key in enumerate(p.ARMS):
            c = row["choices"][key]
            assert c["won"] == wins[a].sum()
            assert c["u"] == (best[a] == 52).sum() and c["ties"] == (best[a] < 0).sum()
            assert c["lost"] == (wins[0] & ~wins[a]).sum()
            assert c["gained"] == (wins[a] & ~wins[0]).sum()
            assert c["lostU"] == (wins[0] & ~wins[a] & (best[0] == 52)).sum()
            if i < 12:
                other = data[i ^ 1, 0]
                goal = np.where(other[:, 5] == other[:, 6], -1, other[:, 3])
                move = (best[0] != goal) & (goal >= 0) & (best[0] >= 0)
                assert (
                    c["goalChanges"] == move.sum()
                    and c["matched"] == (move & (best[a] == goal)).sum()
                )
        assert set(row["metrics"]) == ({"site", "word"} if i < 12 else {"site"})
        for kind, metrics in row["metrics"].items():
            goal = z[1] if kind == "site" else data[i ^ 1, 0]
            for key, res in metrics.items():
                a, b = (9, 10) if key == "U-C" else (0, 9)
                err = ((z[..., a] - z[..., b]) - (goal[:, a] - goal[:, b])) ** 2
                den = err[0]
                for name, loss in zip(p.ARMS, err, strict=True):
                    value = res["values"][name]["value"]
                    if den.sum():
                        assert value == pytest.approx(
                            1 - loss.sum() / den.sum(), abs=1e-9
                        )
                    else:
                        assert value is None
                pairs = (
                    {
                        "only60": den - 2 * err[3],
                        "without60": 2 * err[2] - den,
                        "lead": err[2] - err[3],
                    }
                    if kind == "site"
                    else {
                        "over": den - 2 * err[1],
                        "negative": err[4] - err[1],
                        "rotation": err[5] - err[1],
                        "swap": err[6] - err[1],
                    }
                )
                for k, x in pairs.items():
                    audit(res["tests"][k], x)
                    count += 1
                assert res["pass"] == all(v["pass"] for v in res["tests"].values())
    assert count == doc["tests"] == 161
