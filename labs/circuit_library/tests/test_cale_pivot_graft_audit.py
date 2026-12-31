"""Rescore graft evidence from independent row ordering and all 24 drop orders."""

import json
from itertools import permutations
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_graft as p
from experiments.cale import pivot_graft_verify as verify


def decide(v, ok):
    a, b = (int((v > 0).sum()), int((v < 0).sum()))
    tail = sum(comb(a + b, i) for i in range(b + 1)) / 2 ** (a + b)
    good = bool(
        ok
        and np.sign(v.reshape(4, 24)).sum(1).min() > 0
        and v.mean() > 0
        and tail < 0.025 / 524288
    )
    return tail, good


def rescore(x, u):
    f = [x[k] for k in p.MASKS]
    a, b, c = f[0], x["cut"], x["flip"]
    phi = np.zeros((4, len(a)))
    for perm in permutations(range(4)):
        mask = 0
        for bit in perm:
            nxt = mask | (1 << bit)
            phi[bit] += f[mask] - f[nxt]
            mask = nxt
    assert np.allclose(phi.sum(0), 24 * (a - f[15]))
    m, q, l, d = phi / 24

    def both(v, keys):
        return [(v[k + "P"] - v[k + "N"]) * 0.5 for k in keys]

    s, t, n, r, h = both(
        x, ["size_" + k for k in ("same", "cross", "novel", "query", "order")]
    )
    j, _, v, y, z = both(
        u, ["size_" + k for k in ("same", "cross", "novel", "query", "order")]
    )
    controls = np.max(np.abs([n, r, h]), 0)
    blank = u["cut"]
    uv, other = both(u, ["novel", "same"])
    return [
        a - b,
        a - c,
        x["homeQ"] - c,
        x["homeL"] - c,
        x["sameP"] - b,
        b - x["sameN"],
        (x["sameP"] - x["sameN"]) / 2,
        x["crossP"] - b,
        b - x["crossN"],
        (x["crossP"] - x["crossN"]) / 2,
        x["size_sameP"] - b,
        b - x["size_sameN"],
        x["size_crossP"] - b,
        b - x["size_crossN"],
        s - abs(r),
        s - abs(h),
        s - abs(n),
        s - controls,
        t - controls,
        u["novelP"] - blank,
        blank - u["novelN"],
        uv,
        uv - abs(other),
        v,
        v - np.max(np.abs([y, z, j]), 0),
        np.minimum(s - abs(n), v - abs(j)),
        a - f[8],
        a - f[15],
        f[15] - f[8],
        f[7] - f[15],
        -(phi[0] + phi[1] + phi[2]) / 24,
        -(2 * (phi[0] + phi[1] + phi[2]) + phi[3]) / 48,
        m,
        q,
        l,
        d,
        -m,
        -q,
        -l,
        a - x["weight"],
        x["weight"] - f[15],
        f[1] + f[2] + f[4] + f[8] - 3 * a - f[15],
        (a + b) / 2 - f[8],
        x["sameP"] - (a + b) / 2,
    ]


def verify_transitions(y, rival, data):
    orig = y["native"]

    def correct(x):
        return (x[:, 0] == x[:, 4]) & (x[:, 4] > x[:, 5])

    for name, post in y.items():
        ok = correct(post)
        v = data["events"][name]
        assert (v["wins"], v["gained"], v["lost"]) == (
            ok.sum(),
            (ok & ~correct(orig)).sum(),
            (~ok & correct(orig)).sum(),
        )
    for s, matrix in data["strata"].items():
        active = (
            correct(orig)
            & ((orig[:, 4] - orig[:, 5] <= 1) == s.startswith("near"))
            & ((orig[:, 3] == rival) == s.endswith("Rival"))
        )
        for name, result in matrix.items():
            after = y[name]
            loss = active & ~correct(after)
            recovery = {"crossN": "crossP", "size_sameN": "size_sameP"}.get(
                name, "sameP"
            )
            returned = correct(y[recovery])
            unique = after[:, 4] > after[:, 5]
            assert result["eligibleWins"] == active.sum()
            assert result["lost"] == loss.sum()
            assert (
                result["runnerWon"]
                == (loss & unique & (after[:, 2] == orig[:, 3])).sum()
            )
            assert result["rival"] == (loss & unique & (after[:, 2] == rival)).sum()
            assert (
                result["targetTied"]
                == (loss & ~unique & (after[:, 4] == after[:, 0])).sum()
            )
            assert result["back"] == (loss & returned).sum()
            assert result["newLoss"] == (active & ~loss & ~returned).sum()


@pytest.mark.skipif(not (p.ROOT / "pivot-graft.json").exists(), reason="private scores")
def test_graft_statistics_and_donor_eligibility_from_all_raw_scores():
    jobs, meta = verify.load()
    result = json.loads((p.ROOT / "pivot-graft.json").read_bytes())
    assert all(result[k] == v for k, v in meta.items())

    def read(i, z, fn):
        return np.stack([fn(r[i])[z::2] for r in jobs], 1).reshape(96, -1)

    valid = []
    for i in range(56):
        states = []
        for z in (0, 1):
            y = read(i, z, lambda r: r["live"]["native"])
            diff = (y[:, 0] - np.where(y[:, 0] == y[:, 4], y[:, 5], y[:, 4])).reshape(
                4, 24
            )
            ok = bool(
                (diff > 0).sum() >= 80
                and (diff > 0).sum(1).min() >= 17
                and diff.mean(1).min() > 0
            )
            assert ok == result["baseline"][i][z]["ok"]
            states.append(ok)
        valid.append(all(states))
    series = {}
    n = 0
    for rowno, row in enumerate(result["rows"]):
        i, z = divmod(rowno, 2)
        b, c, w, _ = p.indices(i)
        assert (row["row"], row["placement"], row["context"]) == (i, z, c)
        a = 24 + 16 * b + 4 * c + 2 * w
        u = 24 + 16 * b + 12 + 2 * w
        home = valid[i] and valid[i ^ 1]
        all_ok = (
            home and all(valid[a ^ j] for j in range(4)) and valid[u] and valid[u + 1]
        )
        assert (row["home"], row["transfer"]) == (home, all_ok)
        rival = np.array([ord(pair[z]) - 33 for pair in p.rival(i)])
        for k in p.MATCH:
            target, direction, actual = read(i, z, lambda r, k=k: r["dose"][k]).T
            failures = (
                (target <= 0)
                | (direction <= 0)
                | (actual < 0.95 * target)
                | (actual > 1.05 * target)
            )
            assert int(failures.sum()) == row["dose"][k]["failed"]
            assert not failures.any(), (
                "recheck per-contrast matched gates before a positive claim"
            )
        for stage in p.READS:
            data = row[stage]
            original = {
                k: read(i, z, lambda r, k=k, stage=stage: r[stage][k]) for k in p.NAMES
            }
            verify_transitions(original, rival, data)
            f = {k: x[:, 0] - x[:, 1] for k, x in original.items()}
            extra = {
                k: read(i, z, lambda r, k=k, stage=stage: r["novel"][stage][k])
                for k in p.AUX
            }
            for k, t in extra.items():
                x = original[k]
                assert data["novelTop"][k] == int(
                    ((x[:, 4] > x[:, 5]) & (t.max(1) == x[:, 4])).sum()
                )
            g = {k: x[:, 0] - x[:, 1] for k, x in extra.items()}
            for key, v in zip(p.TESTS, rescore(f, g), strict=True):
                # Specificity compares two donor axes. Keep it subject to donor
                # eligibility even when the receiver alone clears its baseline.
                donor_test = key.startswith(
                    ("same", "cross", "size", "beyond", "novel")
                ) or key in ("specificity", "carryHalf")
                ok = all_ok if donor_test else home
                assert data["means"][key] == pytest.approx(
                    v.mean(), rel=1e-9, abs=1e-10
                )
                for label, signed in (("positive", v), ("negative", -v)):
                    tail, passed = decide(signed, ok)
                    rec = data["tests"][key][label]
                    assert rec["p"] == pytest.approx(tail, rel=1e-9, abs=0)
                    assert rec["passed"] == passed, (i, z, stage, key, label)
                    n += 1
                series.setdefault((c, stage, key), []).append(v)
    assert n == result["tails"] == 8448
    rng = np.random.default_rng(778688)
    draws = np.hstack(
        [rng.multinomial(96, [1 / 96] * 96, size=10000) for _ in range(2)]
    )
    for (c, stage, key), vals in series.items():
        means = np.stack(vals).reshape(2, 8, 96).mean(1).ravel()
        ci = result["summary"][c][stage]["ci"][key]
        assert ci[1] == pytest.approx(means.mean(), abs=1e-9)
        assert np.allclose(
            [ci[0], ci[2]],
            np.quantile(draws @ means / 192, [0.025, 0.975]),
            atol=1e-9,
            rtol=1e-9,
        )


def test_full_replay_exercises_all_signed_tests_on_simulated_scores(
    tmp_path, monkeypatch
):
    from experiments.cale import pivot_graft_report as r

    rng = np.random.default_rng(693)
    w = [("BIWQLR", "RIWQLB")] * 96
    monkeypatch.setattr(p, "words", lambda i: w)
    monkeypatch.setattr(p, "rival", lambda i: [("R", "B")] * 96)
    monkeypatch.setattr(p, "ROOT", tmp_path)
    jobs = []
    for j in range(3):
        rows = []
        for i in range(56):
            a = rng.integers(20, 40, size=(64, 1)) / 8
            base = np.hstack(
                (a, a - 2, np.full((64, 1), 33), np.full((64, 1), 49), a, a - 2)
            )
            base[1::2, 2:4] = [49, 33]
            if i == 24:
                # The first donor fails, but the first receiver stays eligible.
                base[:, 0] = base[:, 5]
            grid = {"native": base}
            extra = {}
            for k in p.row_names(i)[1:]:
                x = base.copy()
                x[:, 0] += rng.integers(-24, 18, size=64) / 8
                x[:, 4] = np.maximum(x[:, 0], x[:, 1])
                x[:, 5] = np.minimum(x[:, 0], x[:, 1])
                lost = x[:, 0] < x[:, 1]
                x[lost, 2:4] = base[lost, 2:4][:, ::-1]
                grid[k] = x
            for k in p.AUX:
                extra[k] = rng.integers(-16, 1, size=(64, 2)) / 8
            if i == 0:
                for name in ("same", "novel"):
                    for sign in ("P", "N"):
                        key = "size_" + name + sign
                        grid[key] = base.copy()
                        extra[key][:] = 0
                grid["size_sameN"][:, 0] -= 1
                extra["size_novelN"][:, 0] = -1
            rows.append(
                {
                    "live": grid,
                    "fixed": grid,
                    "novel": {"live": extra, "fixed": extra},
                    "signals": rng.normal(size=(64, 2, 26)),
                    "dose": {k: np.ones((64, 3)) for k in p.MATCH},
                }
            )
        jobs.append(rows)
    monkeypatch.setattr(verify, "load", lambda *args: (jobs, {}))
    doc = r.core.old.stable(r.run(tmp_path))
    first = doc["rows"][0]
    assert first["home"] and not first["transfer"]
    outcome = first["live"]["tests"]["specificity"]["positive"]
    assert outcome["positive"] == 96 and not outcome["passed"]
    (tmp_path / "pivot-graft.json").write_text(json.dumps(doc))
    test_graft_statistics_and_donor_eligibility_from_all_raw_scores()
