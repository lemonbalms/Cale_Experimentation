"""Use raw endpoints to audit all rotation tests, signed offsets and verdicts."""

import hashlib
import json
from collections import defaultdict

import numpy as np
import pytest
from test_cale_pivot_lime_audit import blocks, compare, groups, rotation_passes

from experiments.cale import pivot_guava as p

pytestmark = pytest.mark.skipif(
    not (p.ROOT / "pivot-guava.json").exists()
    and not any((p.ROOT / "pivot-521").glob("guava-*.json")),
    reason="Local Qwen4 measurements required",
)


def evidence():
    record = json.loads((p.ROOT / "pivot-guava.json").read_bytes())
    jobs = []
    for j in range(3):
        key = f"pivot-521/guava-{j}.json"
        buf = (p.ROOT / key).read_bytes()
        assert hashlib.sha256(buf).hexdigest() == record["hashes"][key]
        worker = json.loads(buf)
        assert worker["tokens"] == record["tokens"][j] and worker["spec"] == p.spec()
        jobs.append(worker["rows"])
    return jobs, record


def fetch(jobs, i, c):
    offset = 96 * (i // 8)
    rows = []
    for j, pair in enumerate(p.pairs()[offset : offset + 96]):
        a = 2 * (j // 3) + int(pair[0][-1] != c)
        assert pair[a % 2][-1] == c
        rows.append((jobs[j % 3][i], a, ord(c if i % 2 else pair[0][0]) - 33))
    return rows


def decode(z):
    a, b, c, d, e, f, g, h, i, j, k, last, live, source = np.array(z).T
    solo = (b, c, d, e)
    omit = (f, g, h, i)
    return {
        "frozen": a - source,
        "live": live - source,
        "update": live - a,
        "direct": j - a,
        "dot": k - a,
        "energy": last - a,
        "drop_dot": j - last,
        "drop_energy": j - k,
        "dot_vs_energy": k - last,
        **{f"solo{m}": x - a for m, x in enumerate(solo)},
        **{f"rest{m}": x - a for m, x in enumerate(omit)},
        **{f"omit{m}": j - x for m, x in enumerate(omit)},
        **{
            f"solo{m}_vs_{n}": x - solo[n]
            for m, x in enumerate(solo)
            for n in range(m + 1, 4)
        },
    }


def raw_cell(rows, g, mat, source):
    return [(row["routes"][g]["records"][mat + "_" + source], n) for row, n, _ in rows]


def inputs(records):
    outputs = {
        k: decode([r[k][n] for r, n in records]) for k in ("rows", "plus", "minus")
    }
    norms = np.asarray([r["norms"][n] for r, n in records])
    q, d, e, r0, r1, dp, ep, change, low, high = norms.transpose(2, 0, 1)
    np.testing.assert_allclose(q + d + e, 1 / r1**2, atol=1e-8, rtol=5e-6)
    np.testing.assert_allclose(
        q + dp + ep, (q**-0.5 + change) ** -2, atol=1e-8, rtol=1e-9
    )
    return {
        **outputs,
        "forecast": np.array([r["forecast"][n] for r, n in records]),
        "norm": np.stack([r1 - r0, change, low, high], axis=-1),
    }


def subtract(a, b):
    x, ok = a
    y, valid = b
    return (
        {
            k: v - y[k]
            if isinstance(v, np.ndarray)
            else {s: t - y[k][s] for s, t in v.items()}
            for k, v in x.items()
        },
        ok and valid,
    )


def add(a, b):
    z, ok = b
    return subtract(
        a,
        (
            {
                k: -v if isinstance(v, np.ndarray) else {s: -t for s, t in v.items()}
                for k, v in z.items()
            },
            ok,
        ),
    )


def differences(t):
    a, b, c, d = [t[k] for k in ("last.own", "last.cross", "first.cross", "first.own")]
    return {
        **t,
        "cue.natural": subtract(a, d),
        "cue.context_last": subtract(a, c),
        "cue.context_first": subtract(b, d),
        "cue.scalar_last": subtract(a, b),
        "cue.scalar_first": subtract(c, d),
        "cue.interaction": add(subtract(subtract(a, b), c), d),
    }


def verify(tests, values, valid):
    total = 0
    for k, x in values["rows"].items():
        assert tests[k]["valid"] == valid
        total += compare(tests[k], x, {s: values[s][k] for s in ("plus", "minus")})
    for j, key in enumerate(("frozen", "direct", "live")):
        errs = abs(values["forecast"][:, :, j].T - values["rows"][key])
        for u, v, k in [
            (0, 1, "geometry_vs_rounded"),
            (1, 2, "rounded_vs_cache"),
            (0, 2, "geometry_vs_cache"),
        ]:
            record = tests[k + "." + key]
            assert record["valid"] == valid
            total += compare(record, errs[u] - errs[v], {})
    assert len(tests) == 36
    return total


def check_fit(obs, pred, q):
    assert obs.shape == pred.shape == (384,)
    assert q["exact"] == sum(obs == pred)
    assert q["mae"] == pytest.approx(np.mean(abs(obs - pred)))
    assert q["error_rms"] == pytest.approx(np.mean((obs - pred) ** 2) ** 0.5)
    assert q["sign"] == np.mean(np.sign(obs) == np.sign(pred))
    if not np.any(obs):
        assert q["relative"] is None and not q["pass"]
    else:
        rel = (sum((obs - pred) ** 2) / sum(obs**2)) ** 0.5
        assert q["relative"] == pytest.approx(rel)
        assert q["pass"] == (rel <= 0.2 and q["sign"] >= 0.85)


def test_reconstruct_every_paired_test_and_panel_from_workers():
    jobs, r = evidence()
    votes, means, misses = defaultdict(list), defaultdict(list), defaultdict(list)
    total = 0
    for i in range(0, 32, 2):
        panel = p.PANELS[i // 8]
        base = [[fetch(jobs, j, c) for c in panel[:2]] for j in (i, i + 1)]
        for g in ("c129", "c116"):
            for mat in ("original", "raw"):
                prefix = ".".join((panel, *p.FRAMES[i % 8][:2], g, mat))
                checks = r["checks"][prefix]
                grid = [{}, {}]
                for ix, q in enumerate(("first", "last")):
                    ok = blocks(base[ix])
                    assert checks["baseline"][q]["eligible"] == ok
                    for src in ("own", "cross"):
                        name = q + "." + src
                        back = ix == 0 and src == "cross"
                        rec = [
                            raw_cell(rows, g, mat, "return" if back else src)
                            for rows in base[1 if back else ix]
                        ]
                        match = all(
                            rotation_passes([z["gram"][n] for z, n in part])
                            for part in groups(rec)
                        )
                        assert checks["geo"][name]["matched"] == match
                        for c, side, griditem in zip(panel[:2], rec, grid, strict=True):
                            orig = raw_cell(base[1 - ix][panel.index(c)], g, mat, "own")
                            if src == "cross":
                                assert [z["values"][n] for z, n in side] == [
                                    z["values"][n] for z, n in orig
                                ]
                            griditem[name] = inputs(side), ok and match
                            misses[f"{panel}.{c}.{g}.{mat}.{name}"].extend(
                                [z["misses"][n] for z, n in side]
                            )
                for c, t in zip(panel[:2], grid, strict=True):
                    for name, (v, valid) in differences(t).items():
                        tag = f"{c}.{g}.{mat}.{name}"
                        means[panel + "." + tag].append(v)
                        ver = r["frames"][prefix + "." + c + "." + name]
                        total += verify(ver, v, valid)
                        votes[tag].append(ver)
    assert total == 230400 == r["count"]
    assert votes.keys() == r["counts"].keys()
    for tag, entries in votes.items():
        assert len(entries) == 8
        for s in ("pos", "neg"):
            assert r["counts"][tag][s] == {
                k: sum(z[k]["verdict"][s] for z in entries) for k in entries[0]
            }
    assert means.keys() == r["panels"].keys()
    for tag, series in means.items():
        assert len(series) == 4
        obs = r["panels"][tag]
        ys = {}
        for k in series[0]["rows"]:
            ys[k] = np.concatenate([row["rows"][k] for row in series])
            assert obs["intervals"][k][0] == pytest.approx(ys[k].mean(), abs=1e-11)
        pred = np.vstack([row["forecast"] for row in series])
        norm = np.vstack([row["norm"] for row in series])
        for j, m in enumerate(("geometry", "rounded", "cache")):
            for t, k in enumerate(("frozen", "direct", "live")):
                check_fit(ys[k], pred[:, j, t], obs["signals"][k][m])
            for u in range(4):
                check_fit(norm[:, u, 0], norm[:, u, j + 1], obs["inverse"][u][m])
        if tag in misses:
            mu = np.asarray(misses[tag])
            assert obs["states_exact"] == (mu == 0).sum(0).tolist()
            assert obs["coordinate_misses"] == mu.sum(0).tolist()
            assert obs["both_exact"] == [
                sum(mu[:, j : j + 2].sum(1) == 0) for j in (0, 2)
            ]
