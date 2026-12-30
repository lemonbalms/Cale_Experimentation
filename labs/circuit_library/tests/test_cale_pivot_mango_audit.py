"""Reconstruct signs, precision errors and allocations independently from worker endpoints."""

import hashlib
import json
from collections import defaultdict

import numpy as np
import pytest
from test_cale_pivot_lime_audit import blocks, tail

from experiments.cale import pivot_mango as p

pytestmark = pytest.mark.skipif(
    not (p.ROOT / "pivot-mango.json").exists()
    and not any((p.ROOT / "pivot-513").glob("mango-*.json")),
    reason="Local Qwen4 measurements required",
)


def evidence():
    record = json.loads((p.ROOT / "pivot-mango.json").read_bytes())
    jobs = []
    for j in range(3):
        key = f"pivot-513/mango-{j}.json"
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


def cast(x):
    # Round mantissas, independent of the analysis bit-mask routine.
    m, e = np.frexp(np.asarray(x, dtype=np.float32).astype(float))
    return np.ldexp(np.rint(m * 256), e - 8)


def errors(items, g, k):
    records = [(r["routes"][g], j) for r, j, _ in items]

    def get(key):
        return np.array([v["runs"][k][key][n] for v, n in records])

    def read(s):
        j = 0 if g == "c129" else 1
        return np.array([v["scores"][k + "_" + s][n] for v, n in records])[
            :, [j, j + 2]
        ]

    def gap(v):
        return v[..., 1] - v[..., 0]

    cube = get("cube")
    assert np.array_equal(cube[:, 0, 0], read("source"))
    assert np.array_equal(cube[:, 0, 1], read("frozen"))
    ideal = cube[:, 15, 1] - cube[:, 15, 0]
    np.testing.assert_allclose(ideal, get("delta"), rtol=1e-10, atol=1e-10)
    blind = cast(cube[:, 8, 0] + get("delta"))
    assert np.array_equal(blind, get("round"))
    assert np.array_equal(cast(cube[:, 8]), get("exact"))
    responses = gap(cube[:, :, 1]) - gap(cube[:, :, 0])
    e = {m: responses[:, m] - responses[:, 15] for m in range(16)}
    e["round"] = responses[:, 0] - (gap(blind) - gap(read("source")))
    e["exact"] = responses[:, 0] - (gap(cast(cube[:, 8, 1])) - gap(cast(cube[:, 8, 0])))
    e["live_head"] = gap(get("live_head")) - gap(cube[:, 8, 0]) - responses[:, 15]
    e["live"] = gap(read("live")) - gap(read("source")) - responses[:, 15]
    return e, responses


def cases(e):
    for name, m in (("native", 0), ("projection", 1), ("write", 2), ("mix", 4)):
        yield "head_vs_" + name, abs(e[m]) - abs(e[8])
        if m:
            yield "only_head_low_vs_" + name, abs(e[7]) - abs(e[15 - m])
    yield "round_vs_linear", abs(e[0]) - abs(e["round"])
    yield "exact_vs_round", abs(e["round"]) - abs(e["exact"])
    yield "head_vs_live_head", abs(e["live_head"]) - abs(e[8])


def verify(rec, z, eligible):
    assert rec["eligible"] == eligible and rec["mean_gain"] == pytest.approx(
        z.mean(), abs=1e-11
    )
    for sign, v in (("pos", z), ("neg", -z)):
        result = rec[sign]
        balances = [int(np.sign(a).sum()) for a in np.split(v, 4)]
        a, b = int(sum(v > 0)), int(sum(v < 0))
        prob = tail(a + b, a)
        assert result["for"] == a and result["against"] == b
        assert prob == result["p"] and result["blocks"] == balances
        assert result["pass"] == (
            eligible and prob < 0.025 / 65536 and min(balances) > 0
        )


def aggregate(panel, rows):
    responses = np.vstack([z[1] for z in rows])
    changes = {k: np.concatenate([z[0][k] for z in rows]) for k in rows[0][0]}
    for k, v in changes.items():
        label = {
            0: "native",
            1: "projection",
            2: "write",
            4: "mix",
            8: "head",
            15: "all",
        }.get(k, str(k))
        summary = panel["results"][label]
        assert summary["rms"] == pytest.approx(
            np.linalg.norm(v) / np.sqrt(384), abs=1e-11
        )
        assert summary["mae"] == pytest.approx(abs(v).mean(), abs=1e-11)
        if isinstance(k, int) or k in ("round", "exact"):
            y = responses[:, k if isinstance(k, int) else 0]
            pred = responses[:, 15] if isinstance(k, int) else y - v
            hit = (np.sign(y) == np.sign(pred)).mean()
            assert summary["sign"] == hit
            den = np.linalg.norm(y)
            assert summary["pass"] == bool(
                den and np.linalg.norm(v) / den <= 0.2 and hit >= 0.85
            )
            if den:
                assert summary["relative"] == pytest.approx(np.linalg.norm(v) / den)
            else:
                assert summary["relative"] is None
    power = [np.mean(changes[m] ** 2) for m in range(16)]
    for i, stage in enumerate(("projection", "write", "mix", "head")):
        bit = 1 << i
        diff = sum(
            (power[m] - power[m + bit]) / (4 if m.bit_count() in (0, 3) else 12)
            for m in range(16)
            if not m & bit
        )
        if power[0]:
            assert panel["allocation"][stage] == pytest.approx(
                diff / power[0], abs=1e-10
            )
        else:
            assert panel["allocation"][stage] is None
        upper = 16 - bit
        lower = upper - bit
        step = responses[:, upper] - responses[:, lower]
        assert panel["increments"][stage] == pytest.approx(np.sqrt(np.mean(step**2)))


def test_all_precision_comparisons_and_error_estimates():
    jobs, r = evidence()
    groups, panels = defaultdict(list), defaultdict(list)
    n = 0
    for i in range(32):
        panel = p.PANELS[i // 8]
        frame = p.FRAMES[i % 8]
        sides = [fetch(jobs, i, c) for c in panel[:2]]
        ok = blocks(sides)
        for g in ("c129", "c116"):
            prefix = ".".join((panel, *frame, g))
            assert r["checks"][prefix]["eligible"] == ok
            for k in ("original", "raw", "static", "plus", "minus"):
                for c, items in zip(panel[:2], sides, strict=True):
                    tag = ".".join((c, frame[-1], g, k))
                    rec = r["frames"][prefix + "." + k + "." + c]
                    e, resp = errors(items, g, k)
                    for name, v in cases(e):
                        verify(rec[name], v, ok)
                        n += 2
                    groups[tag].append(rec)
                    panels[panel + "." + tag].append((e, resp))
    assert n == r["count"] == 12800
    assert set(groups) == set(r["counts"]) and set(panels) == set(r["panels"])
    for tag, records in groups.items():
        assert len(records) == 8
        for s, counts in r["counts"][tag].items():
            assert counts == {
                k: sum(rec[k][s]["pass"] for rec in records) for k in records[0]
            }
    for tag, records in panels.items():
        assert len(records) == 4
        aggregate(r["panels"][tag], records)
