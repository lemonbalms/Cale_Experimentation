"""Reconstruct the paired tests from original worker rows without the report reader."""

import hashlib
import json
from collections import Counter
from functools import lru_cache
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_yew as p

pytestmark = pytest.mark.skipif(
    not (p.ROOT / "pivot-yew.json").exists()
    and not any((p.ROOT / "pivot-481").glob("yew-*.json")),
    reason="Local Qwen4 measurements required",
)


@lru_cache(maxsize=256)
def tail(n, k):
    return sum(comb(n, i) for i in range(k, n + 1)) / 2**n


def record(v):
    a, b = int(sum(v > 0)), int(sum(v < 0))
    blocks = [
        sum(int(x > 0) - int(x < 0) for x in v[j : j + 24]) for j in (0, 24, 48, 72)
    ]
    prob = tail(a + b, a)
    return {
        "for": a,
        "against": b,
        "blocks": blocks,
        "p": prob,
        "pass": prob < 0.025 / 16384 and min(blocks) > 0,
    }


def compare(rec, value, controls):
    # Explicit two-column sums and BLAS may differ by a few ULPs.
    # Votes, exact probabilities, blocks and every decision below remain exact.
    bound = 16 * np.finfo(float).eps * max(1.0, float(np.abs(value).max()))
    assert abs(rec["mean"] - float(value.mean())) <= bound
    assert set(rec["tests"]) == {
        s + "." + k for s in ("pos", "neg") for k in ("zero", *controls)
    }
    for label, vec in (("pos", value), ("neg", -value)):
        ok = rec["valid"]
        for name, u in {"zero": 0, **controls}.items():
            observed = record(vec - abs(u))
            assert rec["tests"][label + "." + name] == observed
            ok = ok and observed["pass"]
        assert ok == rec["verdict"][label]
    return len(rec["tests"])


@pytest.fixture(scope="module")
def evidence():
    report = json.loads((p.ROOT / "pivot-yew.json").read_bytes())
    workers = []
    for j in range(3):
        path = f"pivot-481/yew-{j}.json"
        content = (p.ROOT / path).read_bytes()
        assert hashlib.sha256(content).hexdigest() == report["hashes"][path]
        item = json.loads(content)
        assert item["tokens"] == report["tokens"][j] and item["spec"] == p.spec()
        workers.append(item["rows"])
    return workers, report


def rotation_passes(grams):
    # Pool within one worker and ending only. Recompute squared inequalities
    # directly so a single mismatched group cannot disappear in a global norm.
    g = np.asarray(grams).sum(0)
    a, b, c = np.diagonal(g)
    return bool(
        min(a, b, c) > 0
        and all(
            0.95**2 * a <= h <= 1.05**2 * a and g[0, k] ** 2 <= 0.05**2 * a * h
            for k, h in enumerate((b, c), 1)
        )
    )


def real_rows(workers, i, letter):
    start = i // 8 * 96
    records = []
    for j, pair in enumerate(p.pairs()[start : start + 96]):
        side = 0 if pair[0][-1] == letter else 1
        word = pair[side]
        assert word[-1] == letter
        records.append(
            (workers[j % 3][i], 2 * (j // 3) + side, ord(word[-1 if i % 2 else 0]) - 33)
        )
    return records


def lead(y, target):
    rival = max(v for tok, v in zip(y[5:7], y[7:9], strict=True) if tok != target)
    return y[target - 32 if target in (32, 34) else 4] - rival


def quality(workers, i, dose):
    valid = dict.fromkeys(p.BRANCHES, True)
    for end in "AC":
        rows = real_rows(workers, i, end)
        native = np.array([lead(r["native"][j], truth) for r, j, truth in rows])
        ok = sum(native > 0) >= 80 and all(
            sum(b > 0) >= 17 and sum(b) > 0 for b in np.split(native, 4)
        )
        for j in range(3):
            rec = workers[j][i]["probes"][dose]
            ix = [x[1] for x in rows[j::3]]
            ideal, noise, _ = np.asarray(rec["step"])[ix].T
            ok = (
                ok
                and (0 < ideal @ ideal and noise @ noise <= 0.05**2 * (ideal @ ideal))
                and rotation_passes(np.asarray(rec["gram"])[ix])
            )
            for branch in valid:
                out = rec["paths"][branch]
                valid[branch] = bool(
                    valid[branch]
                    and ok
                    and rotation_passes(np.asarray(out["gram"])[ix])
                )
    return valid


def arrays(rows, flip, *path):
    a = []
    for r, j, t in rows:
        v = r
        for k in path:
            v = v[k]
        a.append(lead(v[j ^ flip], t))
    return np.array(a)


def audit_one(report, rows, key, dose, mode, valid):
    flip = int(mode == "restore")
    original = arrays(rows, 0, "native")
    base = arrays(rows, flip, "native")
    tests = report["frames"][key]["comparisons"]
    n = 0
    for m in p.MIXERS:
        endpoints = {
            k: arrays(rows, flip, "probes", dose, "mixers", m, k)
            for k in ("sum", "mlp", "both", "add")
        }
        stats = report["frames"][key]["counts"][mode + "." + m]
        for role, v in endpoints.items():
            counts = Counter(
                (int(a > 0) << 2) + (int(b > 0) << 1) + int(c > 0)
                for a, b, c in zip(original, base, v, strict=True)
            )
            assert [counts[x] for x in range(8)] == stats["arms"][role]["paths"]
        a, b, y, z = endpoints.values()
        keep = (original > 0) & (base <= 0) & (a <= 0) & (b <= 0)
        assert sum(keep & (y > 0) & (z <= 0)) == stats["joint_not_add"]
        assert sum(keep & (y > 0) & (z > 0)) == stats["also_add"]
        assert sum(keep & (y <= 0) & (z > 0)) == stats["add_not_joint"]
        assert sum((y > 0) != (z > 0)) == stats["changed"]
    assert m == "native"
    for metric in ("win", "margin"):

        def conv(x, metric=metric):
            return np.where(x > 0, 1.0, 0.0) if metric == "win" else x

        for role in p.BRANCHES:
            null = {
                q + "." + s: conv(
                    arrays(rows, flip, "probes", dose, "paths", role, q, s)
                )
                - conv(base)
                for q in ("input_null", "output_null")
                for s in ("plus", "minus")
            }
            entry = tests[mode + "." + role][metric]
            assert entry["valid"] is valid[role]
            n += compare(entry, conv(endpoints[role]) - conv(base), null)
        for role in ("sum", "mlp", "add"):
            entry = tests[mode + ".over_" + role][metric]
            assert entry["valid"] is all(valid.values())
            n += compare(entry, conv(y) - conv(endpoints[role]), {})
    return n


def test_each_quality_gate_path_class_and_paired_sign_is_recomputed(evidence):
    workers, report = evidence
    total = 0
    for i in range(24):
        for dose in p.DOSES:
            key = ".".join((p.PANELS[i // 8], *p.FRAMES[i % 8], dose))
            valid = quality(workers, i, dose)
            assert report["geometry"][key]["valid"] == valid
            for end in "AC":
                rows = real_rows(workers, i, end)
                for mode in p.CONTEXTS:
                    total += audit_one(report, rows, key + "." + end, dose, mode, valid)
    assert total == report["count"] == 13824


def test_weighted_strata_are_computed_before_considering_joint_success(evidence):
    workers, report = evidence
    for i in range(1, 24, 2):
        for dose in p.DOSES:
            rec = report["matched"][p.PANELS[i // 8] + "." + dose][i % 8 // 2]
            data = {}
            for end in "AC":
                cells = {}
                for row, j, truth in real_rows(workers, i, end):
                    alt = row["native"][j ^ 1]
                    if not (
                        lead(row["native"][j], truth) > 0
                        and alt[5] + truth == 66
                        and alt[7] > alt[8]
                    ):
                        continue
                    x = row["probes"][dose]
                    step = abs(x["step"][j ^ 1][0])
                    deficit = -lead(alt, truth)
                    key = int(deficit), int(step // 2) if dose == "axis" else 0
                    ok = lead(x["mixers"]["native"]["both"][j ^ 1], truth) > 0
                    cells.setdefault(key, []).append([int(ok), deficit, step])
                data[end] = cells
            aa, cc = data["A"], data["C"]
            shared = aa.keys() & cc.keys()
            common = {k: min(len(aa[k]), len(cc[k])) for k in shared}
            n = sum(common.values())
            assert rec["n"] == n and rec["sparse"] == (n < 16)
            if not n:
                assert "gap" not in rec
                continue
            for end, table in data.items():
                result = (
                    sum(
                        common[k] * np.sum(table[k], axis=0) / len(table[k])
                        for k in shared
                    )
                    / n
                )
                np.testing.assert_allclose(
                    rec["means"][end], result, atol=1e-10, rtol=0
                )
            np.testing.assert_allclose(
                rec["gap"], np.subtract(rec["means"]["C"], rec["means"]["A"])
            )
