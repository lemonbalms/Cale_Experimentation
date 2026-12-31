"""Replay paired four-way contrasts, answer counts and cluster resampling independently."""

import json
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_parity as p
from experiments.cale import pivot_parity_verify as verify


def contrasts(v, local):
    n = v["native"]
    return [
        n - v["cut"],
        v["add"] - v["base"],
        n - v["flip"],
        v["add"] - v["negative"],
        n - v["cue"],
        n - v["order"],
        v["query"] - v["cue"],
        v["layout"] - v["order"],
        np.minimum(v["same"] - v["cue"], v["same"] - v["order"]),
        *(v[k] - v["flip"] for k in p.MATCH),
        v["borrow"] - v["cut"],
        v["borrow"] - v["reverse"],
        v["borrow"] - n,
        n - v["readCut"],
        n - v["readFlip"],
        v["restFlip"] - v["readFlip"],
        (n + v["flip"]) / 2 - v["readFlip"],
        v["add"] - v["base"] - (n - v["cut"]) / 2,
        ((np.sign(n - v["cut"]) * np.sign(local)) > 0).astype(float) - 0.5,
    ]


def audit(values, result, eligible):
    for label, signed in [("negative", -values), ("positive", values)]:
        a = int((signed > 0).sum())
        b = int((signed < 0).sum())
        prob = sum(comb(a + b, k) for k in range(b + 1)) / 2 ** (a + b)
        verdict = bool(
            eligible
            and prob < 0.025 / 524288
            and signed.mean() > 0
            and np.sign(signed.reshape(4, 24)).sum(1).min() > 0
        )
        assert result[label]["p"] == pytest.approx(prob, rel=1e-9, abs=0)
        assert result[label]["passed"] == verdict


def won(x):
    return (x[:, 0] == x[:, 4]) & (x[:, 4] > x[:, 5])


def good(x):
    margin = (x[:, 0] - np.where(x[:, 0] == x[:, 4], x[:, 5], x[:, 4])).reshape(4, 24)
    return bool(
        won(x).sum() >= 80
        and (margin > 0).sum(1).min() >= 17
        and margin.mean(1).min() > 0
    )


@pytest.mark.skipif(not (p.ROOT / "pivot-parity.json").exists(), reason="private trace")
def test_every_control_loss_repair_and_prompt_group_from_source():
    doc = json.loads((p.ROOT / "pivot-parity.json").read_bytes())
    jobs, meta = verify.load()
    assert all(doc[k] == v for k, v in meta.items())
    trials = 0
    paired = {}
    for n, row in enumerate(doc["rows"]):
        i, z = divmod(n, 2)
        assert (row["row"], row["placement"]) == (i, z)
        first, second = [
            np.array([ord(pair[z][5 * (i % 2)]) - 65 for pair in p.words(i)]),
            np.array([ord(pair[z]) - 65 for pair in p.rival(i)]),
        ]
        for stage in p.READS:
            observed = row[stage]

            def read(k, ix=i, place=z, stage=stage):
                return np.stack(
                    [g[ix][stage][k][place::2] for g in jobs], axis=1
                ).reshape(96, 8)

            a = read("native")
            ready = good(a) and good(read("native", i ^ 1))
            assert ready == row["eligible"]
            assert (
                ready
                and good(read("native", i, 1 - z))
                and good(read("native", i ^ 1, 1 - z))
            ) == row["quartet"]
            series = {}
            for h in p.GROUPS:
                s = np.stack([g[i]["signals"][h][z::2] for g in jobs], axis=1).reshape(
                    96, 2, 26
                )
                ix = np.arange(96)
                v = s[ix, 1, first] - s[ix, 1, second]
                best = np.sum(s[:, 1] >= s[ix, 1, first, None], axis=1) == 1
                worst = np.sum(s[:, 1] <= s[ix, 1, second, None], axis=1) == 1
                natural = np.sum(s[:, 0] >= s[ix, 0, first, None], axis=1) == 1
                assert row["direct"][h] == {
                    "best": best.sum(),
                    "worst": worst.sum(),
                    "pair": (best & worst).sum(),
                    "native": natural.sum(),
                }
                data = observed[h]
                series[h + ".signal"] = v
                scores = {
                    "native": a,
                    **{k: read(h + "." + k) for k in (*p.EDIT, *p.MATCH)},
                }
                gap = {k: x[:, 0] - x[:, 1] for k, x in scores.items()}
                for k, x in scores.items():
                    current = won(x)
                    events = data["events"][k]
                    assert events["wins"] == current.sum()
                    assert events["lost"] == (won(a) & ~current).sum()
                    assert events["gained"] == (current & ~won(a)).sum()
                    series[h + ".gap." + k] = gap[k]
                for k, e in (
                    ("cue", "query"),
                    ("order", "layout"),
                    ("cut", "borrow"),
                    ("flip", "borrow"),
                ):
                    assert data["repairs"][k]["back"] == int(
                        (won(a) & ~won(scores[k]) & won(scores[e])).sum()
                    )
                    assert data["repairs"][k]["newLoss"] == int(
                        (won(a) & won(scores[k]) & ~won(scores[e])).sum()
                    )
                for k, x in zip(p.TESTS, contrasts(gap, v), strict=True):
                    accepted = ready
                    if k in p.MATCH:
                        lengths = np.array([g[i]["dose"][h][k][z::2] for g in jobs])
                        target, control, actual = lengths.reshape(96, 3).T
                        ok = (
                            (target > 0)
                            & (control > 0)
                            & (actual >= target * 0.95)
                            & (actual <= target * 1.05)
                        )
                        assert row["dose"][h][k]["failed"] == int((~ok).sum())
                        accepted &= bool(ok.all())
                    audit(x, data["tests"][k], accepted)
                    trials += 2
                    series[h + "." + k] = x
            more = []
            for k in ("flip", "remove"):
                j, b, c = [series[h + "." + k] for h in ("joint", "seven", "six")]
                more.extend([j - b, j - c, j - (b + c)])
            for k, x in zip(p.FURTHER, more, strict=True):
                audit(x, observed["compare"][k], ready)
                trials += 2
                series[k] = x
            assert set(series) == set(observed["means"])
            for k, x in series.items():
                assert observed["means"][k] == pytest.approx(
                    x.mean(), rel=1e-9, abs=1e-9
                )
                paired.setdefault((row["context"], stage, k), []).append(x)
    assert trials == p.TAILS == doc["tails"] == 13824
    rng = np.random.default_rng(778682)
    draws = np.hstack(
        [rng.multinomial(96, [1 / 96] * 96, size=10000) for _ in range(2)]
    )
    for (c, stage, k), rows in paired.items():
        values = np.stack(rows).reshape(2, 8, 96).mean(1).flatten()
        lo, mid, hi = doc["summary"][c][stage]["ci"][k]
        assert mid == pytest.approx(values.mean(), rel=1e-9, abs=1e-9)
        assert np.allclose(
            [lo, hi],
            np.quantile(draws @ values / 192, [0.025, 0.975]),
            atol=1e-9,
            rtol=1e-9,
        )
