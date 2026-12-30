"""Use raw endpoints to audit all rotation tests, signed offsets and verdicts."""

import hashlib
import json
from collections import defaultdict
from itertools import combinations

import numpy as np
import pytest
from test_cale_pivot_guava_audit import check_fit, differences, raw_cell
from test_cale_pivot_lime_audit import blocks, groups, rotation_passes, tail

from experiments.cale import pivot_cocoa as p

requires_workers = pytest.mark.skipif(
    not (p.ROOT / "pivot-cocoa.json").exists()
    and not any((p.ROOT / "pivot-525").glob("cocoa-*.json")),
    reason="Local Qwen4 measurements required",
)


def evidence(root):
    record = json.loads((root / "pivot-cocoa.json").read_bytes())
    assert record["spec"] == p.spec()
    jobs = []
    for j in range(3):
        key = f"pivot-525/cocoa-{j}.json"
        buf = (root / key).read_bytes()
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


METHODS = ("bf16", "r2", "r4", "r8", "fp32", "fp64")


def compare(test, x, controls, valid):
    assert test["valid"] == valid
    assert test["mean"] == pytest.approx(x.mean(), abs=1e-12)
    assert len(test["tests"]) == 2 * (1 + len(controls))
    for s, y in (("pos", x), ("neg", -x)):
        accepted = valid
        for k, z in {"zero": 0, **controls}.items():
            v = y - abs(z)
            a, b = int(np.count_nonzero(v > 0)), int(np.count_nonzero(v < 0))
            prob = tail(a + b, a)
            sign = np.sign(v).reshape(4, 24).sum(1).astype(int).tolist()
            ok = min(sign) > 0 and prob < 0.025 / 524288
            assert test["tests"][s + "." + k] == {
                "for": a,
                "against": b,
                "p": prob,
                "blocks": sign,
                "pass": ok,
            }
            accepted &= ok
        assert test["verdict"][s] == accepted
    return len(test["tests"])


def decode(raw):
    a, b, *points = np.asarray(raw).T
    omitted3, omitted03, live, source = points[-4:]
    result = {
        "direct": b - a,
        "live": live - source,
        "frozen": a - source,
        "update": live - a,
        "live_drop_dot3": live - omitted3,
        "live_drop_dot03": live - omitted03,
    }
    for j, key in enumerate(("0", "3", "03")):
        u, v, c, nc, e, ne = points[6 * j : 6 * j + 6]
        result.update(
            {
                "solo" + key: u - a,
                "omit" + key: b - v,
                "dot" + key: c - a,
                "drop_dot" + key: b - nc,
                "energy" + key: e - a,
                "drop_energy" + key: b - ne,
                "remaining" + key: nc - a,
                "dot_vs_energy" + key: c - e,
            }
        )
    result.update(
        {
            "pair_vs_0": points[12] - points[0],
            "pair_vs_3": points[12] - points[6],
            "pair_vs_12": points[12] - points[13],
            "dot_pair_vs_0": points[14] - points[2],
            "dot_pair_vs_3": points[14] - points[8],
            "dot3_vs_0": points[8] - points[2],
            "joint": points[12] - points[0] - points[6] + a,
        }
    )
    return result


def inputs(records):
    outputs = {
        k: decode([r[k][n] for r, n in records]) for k in ("rows", "plus", "minus")
    }
    norms = np.asarray([r["norms"][n] for r, n in records])
    q, d, e, r0, r1 = norms.transpose(2, 0, 1)[:5]
    np.testing.assert_allclose(q + d + e, 1 / r1**2, atol=1e-8, rtol=5e-6)
    np.testing.assert_allclose(q, 1 / r0**2, atol=1e-8, rtol=5e-6)
    return {
        **outputs,
        "forecast": np.array([r["forecast"][n] for r, n in records]),
        "norm": np.concatenate([(r1 - r0)[:, :, None], norms[:, :, 5:]], -1),
    }


def verify(tests, values, valid):
    total = 0
    for k, x in values["rows"].items():
        total += compare(
            tests[k], x, {s: values[s][k] for s in ("plus", "minus")}, valid
        )
    for j, k in enumerate(("frozen", "direct", "live")):
        err = abs(values["forecast"][:, :, j].T - values["rows"][k])
        for a, b in combinations(range(6), 2):
            total += compare(
                tests[METHODS[a] + "_vs_" + METHODS[b] + "." + k],
                err[a] - err[b],
                {},
                valid,
            )
    assert len(tests) == 82
    return total


def check_native(rec, items, g, mat):
    def read(k):
        results = []
        for row, n, target in items:
            s = row["routes"][g]["scores"][mat + "_" + k][n]
            j = 0 if g == "c129" else 1
            score = s[target - 32] if 32 <= target <= 35 else s[4]
            ok = target == s[5]
            results.append([ok, score - (s[8] if ok else s[7]), s[j + 2] - s[j]])
        return np.asarray(results).T

    start, _, base = read("source")
    assert len(start) == 384 and len(rec) == 10
    for k, v in rec.items():
        ok, lead, gap = read(k)
        assert (sum(ok), sum(lead > 0), sum(lead == 0)) == (
            v["correct"],
            v["strict"],
            v["ties"],
        )
        assert (sum(ok > start), sum(ok < start)) == (v["gained"], v["lost"])
        for name, vec in (("margin", lead), ("gap", gap), ("gap_change", gap - base)):
            assert v[name] == pytest.approx(vec.mean(), abs=1e-11)


def test_audit_uses_current_report_and_rejects_replaced_worker(tmp_path):
    (tmp_path / "pivot-525").mkdir()
    report = {"spec": p.spec(), "tokens": [10, 20, 30], "hashes": {}}
    for j, token in enumerate(report["tokens"]):
        key = f"pivot-525/cocoa-{j}.json"
        worker = {"spec": p.spec(), "tokens": token, "rows": [j]}
        buf = json.dumps(worker).encode()
        (tmp_path / key).write_bytes(buf)
        report["hashes"][key] = hashlib.sha256(buf).hexdigest()
    (tmp_path / "pivot-cocoa.json").write_text(json.dumps(report))
    assert evidence(tmp_path) == ([[0], [1], [2]], report)
    (tmp_path / "pivot-525/cocoa-1.json").write_text("{}")
    with pytest.raises(AssertionError):
        evidence(tmp_path)


@requires_workers
def test_reconstruct_every_paired_test_and_panel_from_workers():
    jobs, r = evidence(p.ROOT)
    votes, means, misses = defaultdict(list), defaultdict(list), defaultdict(list)
    native = defaultdict(list)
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
                        assert checks["geo"][name]["total"]["matched"] == match
                        streams = all(
                            rotation_passes([z["streams"][n][j] for z, n in part])
                            for part in groups(rec)
                            for j in range(4)
                        )
                        assert checks["geo"][name]["streams"]["matched"] == streams
                        match &= streams
                        assert checks["geo"][name]["matched"] == match
                        for c, side, griditem in zip(panel[:2], rec, grid, strict=True):
                            if src == "own":
                                native[f"{panel}.{c}.{g}.{mat}.{name}"].extend(
                                    base[ix][panel.index(c)]
                                )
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
    assert total == 399360 == r["count"]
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
        for j, m in enumerate(METHODS):
            for t, k in enumerate(("frozen", "direct", "live")):
                check_fit(ys[k], pred[:, j, t], obs["signals"][k][m])
            for u in range(4):
                check_fit(norm[:, u, 0], norm[:, u, j + 1], obs["inverse"][u][m])
        if tag in misses:
            mu = np.asarray(misses[tag])
            assert obs["states_exact"] == (mu == 0).sum(0).tolist()
            assert obs["coordinate_misses"] == mu.sum(0).tolist()
            assert obs["both_exact"] == [
                sum(mu[:, j : j + 2].sum(1) == 0) for j in range(0, 12, 2)
            ]

        if tag in native:
            _, _, g, mat, _, _ = tag.split(".")
            check_native(obs["behavior"], native[tag], g, mat)
        else:
            assert "behavior" not in obs
