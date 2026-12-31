"""Independent arithmetic on raw scores, with alternative job and mask order."""

import json
import math
from functools import cache
from itertools import permutations, product

import numpy as np
import pytest

from experiments.cale import pivot_diction as p
from experiments.cale import pivot_diction_verify as verify


@cache
def tail(pos, neg):
    n = pos + neg
    return sum(math.comb(n, k) for k in range(neg + 1)) / 2**n


def recount(values, ready, stored):
    assert set(values) == set(stored["tests"])
    for key, v in values.items():
        pos = int((v > 0).sum())
        neg = int((v < 0).sum())
        net = np.sign(v).reshape(4, 24).sum(1)
        for side, a, b, d in [("positive", pos, neg, 1), ("negative", neg, pos, -1)]:
            test = stored["tests"][key][side]
            assert [a, b, 96 - a - b] == [
                test[x] for x in ("positive", "negative", "ties")
            ]
            assert test["quarters"] == (d * net).tolist()
            level = tail(a, b)
            assert math.isclose(level, test["p"], rel_tol=1e-9)
            assert math.isclose(d * v.mean(), test["mean"], abs_tol=1e-10, rel_tol=1e-9)
            assert test["passed"] == bool(
                ready
                and min(d * net) > 0
                and d * v.mean() > 0
                and level < 0.025 / 524288
            )
    return 2 * len(values)


def oracle(a, b):
    f = dict(zip(p.MASKS, a - b, strict=True))
    home, away = f["home"], f["QGKV"]
    shift = home - away
    out = {
        "positive": a[0],
        "negative": -b[0],
        "home": home,
        "away": -away,
        "shift": shift,
    }
    for name in p.MASKS:
        if name in ("home", "QGKV"):
            continue
        if name in p.CUBE:
            other = "".join(x for x in "QGKV" if x not in name)
        elif name.startswith("except."):
            other = name.split(".")[1]
        else:
            other = "except." + name
        out[name + ".put"] = home - f[name]
        out[name + ".back"] = f[other] - away
        out[name + ".putHalf"] = (home + away) / 2 - f[name]
        out[name + ".backHalf"] = f[other] - (home + away) / 2
        out[name + ".turn"] = -f[name]
        out[name + ".return"] = f[other]
    for name, k in product(
        ("late", "keyLate", "valueLate"), ("word", "early", "markers")
    ):
        out[name + ".put." + k] = f[k] - f[name]
        out[name + ".back." + k] = f["except." + name] - f["except." + k]
    for char in "QGKV":
        out["phi." + char] = np.zeros(96)
    for order in permutations("QGKV"):
        prev = "home"
        for char in order:
            nxt = "".join(x for x in "QGKV" if x == char or x in prev)
            out["phi." + char] += f[prev] - f[nxt]
            prev = nxt
    for char in "QGKV":
        out["phi." + char] /= 24
    return out


def expand(scores):
    lookup = dict(zip(p.NAMES, scores, strict=True))

    def contrast(m, s):
        v = np.array(
            [lookup[p.arm(m, (q, k, s))] for k, q in product((0, 1), repeat=2)]
        )
        return (v[2] - v[3]) - (v[0] - v[1])

    return {
        "lead": np.array([contrast(m, 58) - contrast(m, 61) for m in p.MASKS]),
        "damage": np.array(
            [lookup[p.arm(m, "same")] - lookup[p.arm(m, "opposite")] for m in p.MASKS]
        ),
    }


def matrix(jobs, i, z, part):
    xs = [j[i] for j in jobs]
    post = np.concatenate([np.asarray(t["post"])[:, z::2] for t in xs], axis=1)
    order = [n % 3 * 32 + n // 3 for n in range(96)]
    series = {"post": expand(post[:, order])}
    for stage in p.READS:
        y = np.concatenate(
            [np.asarray([t[stage][k] for k in p.NAMES])[:, z::2] for t in xs], axis=1
        )[:, order]
        runner = np.concatenate(
            [np.asarray(t[stage + "Runner"])[:, z::2] for t in xs], axis=1
        )[:, order]
        series[stage] = expand(y[:, :, 0] - y[:, :, 1])
        series["runner" if stage == "live" else "runnerFixed"] = expand(
            y[:, :, 0] - runner
        )
        wins = (y[:, :, 0] == y[:, :, 4]) & (y[:, :, 4] > y[:, :, 5])
        loss = wins[0] & ~wins[1]
        obs = part["events"][i // 2 % 2][stage]
        assert obs["lost"] == int(loss.sum())
        restored = {}
        for s in p.RESTORE:
            idx = p.NAMES.index("back." + s)
            restored[s] = loss & wins[idx]
            assert obs[s + ".won"] == int(restored[s].sum())
            assert obs[s + ".new"] == int((wins[0] & wins[1] & ~wins[idx]).sum())
            lost_runner = loss & (y[1, :, 0] <= runner[1])
            assert obs[s + ".runnerBack"] == int(
                (lost_runner & (y[idx, :, 0] > runner[idx])).sum()
            )
        assert obs["common"] == int((restored["assistant"] & restored["late"]).sum())
        if stage == "live":
            won = wins[0]
            delta = y[0, :, 0] - np.where(
                y[0, :, 0] == y[0, :, 4], y[0, :, 5], y[0, :, 4]
            )
            eligible = (
                won.sum() >= 80
                and won.reshape(4, 24).sum(1).min() >= 17
                and delta.reshape(4, 24).mean(1).min() > 0
            )
            indices = np.nonzero(won & (~wins[1] | ~wins[p.NAMES.index("back.late")]))[
                0
            ]
            for e, n in zip(part["cases"][i // 2 % 2], indices, strict=True):
                assert e["stem"] == (i // 12) * 96 + n + 1 and e["runner"] == y[0, n, 3]
                for k, v in e["scores"].items():
                    idx = {"native": 0, "swap": 1}.get(k)
                    if idx is None:
                        idx = p.NAMES.index("back." + k)
                    assert (
                        v[1] == y[idx, n, 0] - runner[idx, n] and v[4] == wins[idx, n]
                    )
    return series, won, eligible


def check_part(j, doc):
    jobs, meta, _ = verify.load(j)
    assert doc["sources"][j] == meta
    n = 0
    for start in range(0, p.CELLS, 4):
        block, panel = start // 12, start // 4 % 3
        r = doc["rows"][j * 12 + start // 2 : j * 12 + start // 2 + 2]
        table = {
            (w, q, z): matrix(jobs, start + 2 * w + q, z, r[q]["orders"][z])
            for w, q, z in product((0, 1), repeat=3)
        }
        ready = all(x[2] for x in table.values())
        for q, row in enumerate(r):
            assert [row[k] for k in ("context", "panel", "block", "cue", "valid")] == [
                j,
                panel,
                block,
                q,
                ready,
            ]
            for stage, effect in product(p.STAGES, p.EFFECTS):
                orders = []
                for z in (0, 1):
                    a, b = (table[w, q, z] for w in (0, 1))
                    ok = a[1] & b[1]
                    assert row["orders"][z]["common"] == ok.sum()
                    orders.append(
                        np.array([w[0][stage][effect] for w in (a, b)])
                        * (ok if stage.startswith("runner") else 1)
                    )
                for i, values in enumerate([np.mean(orders, 0), *orders]):
                    n += recount(
                        oracle(*values), ready, row["results"][i][stage + "." + effect]
                    )
    return n


@pytest.mark.skipif(
    not (p.ROOT / "pivot-diction.json").exists(),
    reason="requires all private decoder scores",
)
def test_each_signed_comparison_and_winner_against_original_scores():
    doc = json.loads((p.ROOT / "pivot-diction.json").read_bytes())
    assert sum(check_part(j, doc) for j in (0, 1)) == doc["tails"] == 263520


def test_alternative_factor_average_and_orientation():
    from experiments.cale import pivot_diction_report as report

    rng = np.random.default_rng(698)
    pair = rng.integers(-1024, 1024, (2, len(p.NAMES), 96)) / 8
    for k in p.EFFECTS:
        actual = report.contrasts([report.expand(v)[k] for v in pair])
        ref = oracle(*(expand(v)[k] for v in pair))
        assert set(actual) == set(ref) and all(
            np.array_equal(actual[name], ref[name]) for name in ref
        )
