"""Reconstruct the paired tests from original worker rows without the report reader."""

import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_plum as p

pytestmark = pytest.mark.skipif(
    not (p.ROOT / "pivot-plum.json").exists()
    and not any((p.ROOT / "pivot-497").glob("plum-*.json")),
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
        "pass": prob < 0.025 / 131072 and min(blocks) > 0,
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
    report = json.loads((p.ROOT / "pivot-plum.json").read_bytes())
    workers = []
    for j in range(3):
        path = f"pivot-497/plum-{j}.json"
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


CUTS = [
    "low",
    "silu",
    "pre",
    "gate",
    "feature",
    "linear",
    "activated",
    "product",
    "shared",
    "state",
    "mixed",
]
PATHS = [f"m{k}" for k in range(1, 16)] + ["content", "weights", "act", "up"]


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

    host, joint = read("host"), read("m15")
    assert np.array_equal(host[:, 1], host[:, 2])
    delta = {}
    controls = {}
    total = 0
    for label in PATHS + CUTS:
        val = read(label)
        start, stop = (val, host) if label in PATHS else (joint, val)
        delta[label] = stop - start
        controls[label] = {
            sign: read(label, sign) - start for sign in ["plus", "minus"]
        }
        behavior = frame["behavior"][label]
        assert behavior["gained"] == sum(delta[label][:, 3] > 0)
        assert behavior["lost"] == sum(delta[label][:, 3] < 0)
    delta["excess"] = (
        read("m1") + read("m2") + read("m4") + read("m8") - 3 * host - joint
    )
    controls["excess"] = {
        s: controls["m15"][s] - sum(controls[k][s] for k in ("m1", "m2", "m4", "m8"))
        for s in ("plus", "minus")
    }
    ctx = {**ctx, "excess": all(ctx[k] for k in ("m1", "m2", "m4", "m8", "m15"))}
    last = joint
    for k in CUTS:
        current = read(k)
        tag = "step." + k
        controls[tag] = {}
        ctx[tag] = True
        delta[tag] = current - last
        last = current
    for name, values in delta.items():
        for j, metric in enumerate(("pair", "fixed", "margin", "win")):
            obs = frame["comparisons"][name][metric]
            assert obs["valid"] == bool(eligible and ctx[name])
            total += compare(
                obs, values[:, j], {s: arr[:, j] for s, arr in controls[name].items()}
            )
    # Check the order contributions using explicit inclusion/exclusion.
    order = defaultdict(list)
    for mask in range(1, 16):
        parts = [
            ((-1) ** (mask.bit_count() - sub.bit_count())) * delta[f"m{sub}"]
            for sub in range(1, 16)
            if mask & sub == sub
        ]
        order[mask.bit_count()].append(sum(parts))
    for k, vals in order.items():
        delta[f"order{k}"] = sum(vals)
    delta["remainder"] = delta["excess"] + joint - last
    return total, {k: v.mean(0) for k, v in delta.items()}


def test_votes_blocks_and_four_way_decomposition(evidence):
    jobs, report = evidence
    count = 0
    summary = defaultdict(list)
    passed = defaultdict(list)
    for i in range(32):
        panel = p.PANELS[i // 8]
        rows = [fetch(jobs, i, letter) for letter in panel[:2]]
        eligible = blocks(rows)
        for group in ("one", "rest"):
            prefix = ".".join((panel, *p.FRAMES[i % 8], group))
            ctx = report["checks"][prefix]
            assert eligible == ctx["baseline"]["eligible"]
            valid = {}
            for name in PATHS + CUTS:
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
    assert count == 106496 == report["count"]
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


def test_stage_profiles_recomputed_on_both_precision_paths(evidence):
    jobs, r = evidence
    masks = [3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15]
    for tag, g in r["profile"].items():
        panel, c, cue, group = tag.split(".")
        start = 8 * p.PANELS.index(panel) + int(cue == "last")
        indices = [fetch(jobs, i, c) for i in range(start, start + 8, 2)]
        for mode, stages in g.items():
            for name, values in stages.items():
                raw = np.array(
                    [
                        row["routes"][group]["geometry"][mode][name][n]
                        for frame in indices
                        for row, n, _ in frame
                    ]
                )
                assert raw.shape == (384, 11, 3)
                rms = np.linalg.norm(raw, axis=0) / np.sqrt(384)
                for k, vec in zip(masks, rms, strict=True):
                    a = values[str(k)]
                    assert np.allclose(
                        [a["change"], a["departure"], a["round"]],
                        vec,
                        rtol=1e-11,
                        atol=1e-14,
                    )
                    if vec[0]:
                        assert np.isclose(
                            a["ratio"], vec[1] / vec[0], rtol=1e-11, atol=1e-14
                        )
                    else:
                        assert a["ratio"] is None
