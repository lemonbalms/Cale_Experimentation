"""Reconstruct all primary point estimates from the private records independently."""

import json
from collections import Counter
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_waypoint as p


def candidate(a):
    score = a[..., 0]
    return (score == a[..., 4]) & (a[..., 4] > a[..., 5])


def recount(values):
    a = np.asarray(values)
    assert a.shape == (len(p.KEYS), 96)
    plus = np.count_nonzero(a > 0, axis=1)
    minus = np.count_nonzero(a < 0, axis=1)
    quarter = np.sign(a.reshape(-1, 4, 24)).sum(2).astype(int)
    return np.column_stack([plus, minus, quarter])


def accepted(counts, mean, side):
    a, b = counts[:2] if side == 1 else counts[1::-1]
    # Evaluate the opposite tail via binomial symmetry without floating point.
    if side * mean <= 0 or min(side * x for x in counts[2:]) <= 0:
        return False
    return 40 * p.FAMILY * sum(comb(a + b, k) for k in range(b + 1)) < (1 << (a + b))


def test_signs_treat_identical_scores_as_ties():
    assert not accepted([0, 0, 0, 0, 0, 0], 0, 1)
    assert accepted([0, 96, -24, -24, -24, -24], -1, -1)
    assert not accepted([70, 0, 22, 24, 24, 0], 1, 1)
    assert accepted([70, 0, 22, 24, 23, 1], 1, 1)


def literal(lead):
    # Relative-position effect = cost under changed keys minus cost
    # under native keys for V58, then subtract the equivalent V61 effect.
    y = lead[:, 1:]
    a, b, c, d, e, f, g, h = np.moveaxis(y, 1, 0)
    return ((c - g) - (a - e)) - ((d - h) - (b - f))


def audit_contrasts(values):
    f = dict(zip(p.ARMS, values, strict=True))
    original, flipped = f["home"], f["away"]
    t = original - flipped
    out = {"home": original, "away": -flipped, "total": t}
    for layer in p.LAYERS:
        for name in p.SITES:
            tag = f"{layer}.{name}"
            for how in (
                ("open", "only", "closed") if name in ("word", "late") else ("open",)
            ):
                if layer == 35 and how != "open":
                    active = (name == "late" and how == "only") or (
                        name == "word" and how == "closed"
                    )
                    insert = f[tag + ".put.open"] if active else original
                    restore = f[tag + ".back.open"] if active else flipped
                else:
                    insert = f[tag + ".put." + how]
                    restore = f[tag + ".back." + how]
                key = tag + "." + how + "."
                middle = (original + flipped) / 2
                out[key + "put"] = original - insert
                out[key + "back"] = restore - flipped
                out[key + "turn"] = -insert
                out[key + "return"] = restore
                out[key + "putHalf"] = middle - insert
                out[key + "backHalf"] = restore - middle
        for s in ("word", "late"):
            for direction in ("put", "back"):
                tag = f"{layer}.{s}."
                k = tag + direction + "."
                live = out[tag + "open." + direction]
                rest = out[tag + "closed." + direction]
                isolated = out[tag + "only." + direction]
                out[k + "blocked"] = live - rest
                out[k + "halfBlocked"] = (live - 2 * rest) / 2
                out[k + "onlyVsRest"] = isolated - rest
                for c in ("early", "markers"):
                    out[k + c] = live - out[f"{layer}.{c}.open.{direction}"]
    assert set(out) == set(p.KEYS)
    return np.stack([out[k] for k in p.KEYS])


def reconstruct(path, begin):
    parts = []
    for job in range(3):
        with np.load(path / f"live-{job}-{begin}.npz", allow_pickle=False) as archive:
            parts.append(
                archive["scores"].astype(float).reshape(4, len(p.ARMS), 9, 32, 2, 8)
            )
    src = np.empty((4, len(p.ARMS), 9, 96, 2, 8))
    for j in range(3):
        src[:, :, :, j::3] = parts[j]
    return src


def inspect(row, raw):
    result = Counter()
    y = np.stack(raw)
    assert y.shape == (2, len(p.ARMS), 9, 96, 2, 8)
    hit = candidate(y[:, 0, 0])
    assert int(hit.all(0).sum()) == row["common"]
    for metric, col in zip(p.OUTCOMES, (1, 6, 7), strict=True):
        pair = np.stack([literal(a[..., 0] - a[..., col]) for a in y])
        if col > 1:
            pair[:, :, ~hit.all(0)] = 0
        out = audit_contrasts(pair[0] - pair[1])
        for j, m in enumerate((out.mean(2), out[:, :, 0], out[:, :, 1])):
            test = row["tests"][metric][j]
            mu = m.mean(1)
            counts = recount(m)
            assert np.allclose(mu, test["mean"], rtol=0, atol=1e-8)
            assert np.array_equal(counts, test["counts"])
            original = (
                pair[:, 0].mean((1, 2)) if j == 0 else pair[:, 0, :, j - 1].mean(1)
            )
            assert np.allclose(original, test["original"], rtol=0, atol=1e-8)
            for sign, direction in ((1, "positive"), (-1, "negative")):
                keys = [
                    key
                    for key, v, w in zip(p.KEYS, test["counts"], mu, strict=True)
                    if row["valid"] and accepted(v, w, sign)
                ]
                assert keys == test[direction]
                result["directions"] += len(p.KEYS)
            if row["panel"] != 1:
                result.update(
                    (metric, "split" if j else "passed", x) for x in test["gates"]
                )
    for k, g in enumerate(p.ARMS):
        event = row["live"][g]
        after = candidate(y[:, k, 0])
        assert int(after.sum()) == event["won"]
        assert int((hit & ~after).sum()) == event["lost"]
        assert int((~hit & after).sum()) == event["gained"]
    return result


def test_private_full_factorial():
    path = p.ROOT / "pivot-waypoint.json"
    if not path.exists():
        pytest.skip("needs both private replay results")
    report = json.loads(path.read_bytes())
    assert report["keys"] == list(p.KEYS)
    totals = Counter()
    for j in (0, 1):
        root = p.ROOT / f"pivot-{702 + j}"
        for n in range(0, 24, 4):
            y = reconstruct(root, n)
            for q in (0, 1):
                row = report["rows"][j * 12 + n // 2 + q]
                assert (j, n // 12, n // 4 % 3, q) == tuple(
                    row[k] for k in ("context", "block", "panel", "cue")
                )
                totals.update(inspect(row, (y[q], y[q + 2])))
    assert totals.pop("directions") == p.TAILS
    assert totals == Counter(
        {
            (metric, scope, k): count
            for metric in p.OUTCOMES
            for scope in ("passed", "split")
            for k, count in report["primary"][metric][scope].items()
        }
    )
