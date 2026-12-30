"""Reconstruct the paired tests from original worker rows without the report reader."""

import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_lime as p

pytestmark = pytest.mark.skipif(
    not (p.ROOT / "pivot-lime.json").exists()
    and not any((p.ROOT / "pivot-501").glob("lime-*.json")),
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
        "pass": prob < 0.025 / 262144 and min(blocks) > 0,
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
    report = json.loads((p.ROOT / "pivot-lime.json").read_bytes())
    workers = []
    for j in range(3):
        path = f"pivot-501/lime-{j}.json"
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


def fetch(jobs, i, letter):
    offset = 96 * (i // 8)
    rows = []
    for j, pair in enumerate(p.pairs()[offset : offset + 96]):
        a = 2 * (j // 3) + int(pair[0][-1] != letter)
        assert pair[a % 2][-1] == letter
        rows.append((jobs[j % 3][i], a, ord(letter if i % 2 else pair[0][0]) - 33))
    return rows


def measure(raw, answer, letter):
    a, b, c, d, f, top, _, best, next_best = raw[:9]
    oriented = {"A": a - c, "B": b - d, "C": c - a, "D": d - b}
    gap = {32: a, 33: b, 34: c, 35: d}.get(answer, f) - (
        next_best if top == answer else best
    )
    fixed = (
        {32: a, 33: b, 34: c, 35: d}.get(answer, f) - raw[9] if len(raw) == 10 else gap
    )
    return [oriented[letter], fixed, gap, float(gap > 0)]


def blocks(rows):
    for side in rows:
        lead = np.array(
            [measure(r["native"][n], answer, "A")[1] for r, n, answer in side]
        )
        if sum(lead > 0) < 80 or any(
            sum(g > 0) < 17 or sum(g) <= 0 for g in lead.reshape(4, 24)
        ):
            return False
    return True


def groups(rows):
    for side in rows:
        for j in range(3):
            yield side[j::3]


EXPECTED = ["restore"] + [
    o + "_" + t
    for o in ("native", "switch")
    for t in ("total", "upstream", "curve", "cross")
]


def verify(items, c, group, ctx, eligible, frame):
    def read(key, rotation=None):
        series = []
        for row, n, truth in items:
            trace = row["routes"][group]
            native = row["native"][n]
            assert row["rival"][n] == (native[6] if native[5] == truth else native[5])
            raw = (
                trace["scores"][key]
                if rotation is None
                else trace["controls"][key][rotation]
            )
            series.append(measure(raw[n], truth, c))
        return np.array(series)

    host, joint = read("host"), read("switch")
    assert np.array_equal(host[:, 1], host[:, 2])
    total = 0
    delta = {"restore": host - joint}
    controls = {}
    ctx = dict(ctx)
    for label in EXPECTED:
        if label.startswith("native_"):
            delta[label] = host - read(label)
            controls[label] = {s: host - read(label, s) for s in ("plus", "minus")}
        else:
            if label != "restore":
                delta[label] = read(label) - joint
            controls[label] = {s: read(label, s) - joint for s in ("plus", "minus")}
        beh = frame["behavior"][label]
        assert beh["gained"] == sum(delta[label][:, 3] > 0)
        assert beh["lost"] == sum(delta[label][:, 3] < 0)
        assert beh["after"] - beh["before"] == beh["gained"] - beh["lost"]
    for o in ["switch", "native"]:
        k = o + "_contrast"
        a, b = o + "_curve", o + "_cross"
        ctx[k] = ctx[a] and ctx[b]
        sign = 1 if o == "switch" else -1
        delta[k] = sign * (read(a) - read(b))
        controls[k] = {s: sign * (read(a, s) - read(b, s)) for s in ("plus", "minus")}
    for name, values in delta.items():
        for j, metric in enumerate(("pair", "fixed", "margin", "win")):
            obs = frame["comparisons"][name][metric]
            assert obs["valid"] == bool(eligible and ctx[name])
            total += compare(
                obs, values[:, j], {s: arr[:, j] for s, arr in controls[name].items()}
            )
    return total, {
        k: v.mean(0) for k, v in {"host": host, "switch": joint, **delta}.items()
    }


def test_votes_blocks_and_both_endpoint_deletions(evidence):
    jobs, report = evidence
    count = 0
    summary = defaultdict(list)
    passed = defaultdict(list)
    for i in range(32):
        panel = p.PANELS[i // 8]
        rows = [fetch(jobs, i, letter) for letter in panel[:2]]
        eligible = blocks(rows)
        for group in p.GROUPS:
            prefix = ".".join((panel, *p.FRAMES[i % 8], group))
            ctx = report["checks"][prefix]
            assert eligible == ctx["baseline"]["eligible"]
            valid = {}
            for name in EXPECTED:
                valid[name] = all(
                    rotation_passes(
                        [
                            r["routes"][group]["controls"][name]["gram"][n]
                            for r, n, _ in g
                        ]
                    )
                    for g in groups(rows)
                )
                assert valid[name] == ctx["controls"][name]["matched"]
            for c, side in zip(panel[:2], rows, strict=True):
                frame = report["frames"][prefix + "." + c]
                n, means = verify(side, c, group, valid, eligible, frame)
                count += n
                tag = ".".join((c, p.FRAMES[i % 8][2], group))
                summary[panel + "." + tag].append(means)
                passed[tag].append(frame["comparisons"])
    assert count == 152064 == report["count"]
    for key, group in summary.items():
        assert len(group) == 4
        for name in group[0]:
            x = np.mean([r[name] for r in group], axis=0)
            y = [
                report["intervals"][key][name + "." + m][0]
                for m in ("pair", "fixed", "margin", "win")
            ]
            assert np.allclose(x, y, atol=1e-10, rtol=0)
    for tag, records in passed.items():
        assert len(records) == 8
        for metric, tests in report["repeated"][tag].items():
            for sign, keys in tests.items():
                assert set(keys) == {
                    k
                    for k in records[0]
                    if all(q[k][metric]["verdict"][sign] for q in records)
                }
