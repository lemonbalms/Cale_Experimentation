"""Reconstruct the paired tests from original worker rows without the report reader."""

import hashlib
import json
from collections import Counter
from functools import lru_cache
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_pine as p

pytestmark = pytest.mark.skipif(
    not (p.ROOT / "pivot-pine.json").exists()
    and not any((p.ROOT / "pivot-477").glob("pine-*.json")),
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
        "pass": prob < 0.025 / 65536 and min(blocks) > 0,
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
    report = json.loads((p.ROOT / "pivot-pine.json").read_bytes())
    workers = []
    for j in range(3):
        path = f"pivot-477/pine-{j}.json"
        content = (p.ROOT / path).read_bytes()
        assert hashlib.sha256(content).hexdigest() == report["hashes"][path]
        item = json.loads(content)
        assert item["tokens"] == report["tokens"][j] and item["spec"] == p.spec()
        workers.append(item["rows"])
    return workers, report


def test_same_inputs_and_crossed_residual_scores_as_473(evidence):
    if not any((p.ROOT / "pivot-473").glob("fir-*.json")):
        pytest.skip("Prior 473 measurements required")
    workers, report = evidence
    previous = json.loads((p.ROOT / "pivot-fir.json").read_bytes())
    assert report["tokens"] == previous["tokens"]
    assert report["spec"]["pairs"] == previous["spec"]["pairs"]

    def equal(y, v):
        # 473 stored two leading non-C scores. 477 stores the top two over the
        # full vocabulary. Even a tie must leave the same top score values.
        assert len(y) == len(v) == 64
        for a, b in zip(y, v, strict=True):
            assert a[:5] == b[:5]
            sorted_scores = sorted(
                [(b[2], 34), (b[7], b[5]), (b[8], b[6])], reverse=True
            )
            assert a[7:] == [x for x, i in sorted_scores[:2]]
            if a[7] > a[8]:
                assert a[5] == sorted_scores[0][1]

    for j, rows in enumerate(workers):
        path = f"pivot-473/fir-{j}.json"
        raw = (p.ROOT / path).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == previous["hashes"][path]
        past = json.loads(raw)["rows"]
        for current, old in zip(rows, past, strict=True):
            for k in ("matrices", "restored", "scores", "turns", "steps"):
                assert current[k] == old[k]
            equal(current["native"], old["native"])
            z = old["repair"]["pulse"]
            v = current["probes"]["pulse"]
            equal(v["damaged"], z["z0m0"]["logits"])
            for part, k in (("sum", "z1m0"), ("mlp", "z0m1"), ("both", "z1m1")):
                data = v["restore"]["all"]["paths"][part]
                equal(data["output"], z[k]["logits"])
                assert data["gram"] == z[k]["gram"]
                for side in ("plus", "minus"):
                    equal(data["output_null"][side], z[k]["rotated"][side])


def vectors(rows, *path):
    margins = []
    for row, j, truth in rows:
        data = row
        for hop in path:
            data = data[hop]
        y = data[j]
        actual = y[truth - 32] if truth in (32, 34) else y[4]
        best = max(v for t, v in zip(y[5:7], y[7:9], strict=True) if t != truth)
        margins.append(actual - best)
    z = np.array(margins)
    return {"margin": z, "win": (z > 0).astype(float)}


def verify(frame, rows, dose):
    n = 0
    clean = vectors(rows, "native")
    changed = vectors(rows, "probes", dose, "damaged")
    for mode in ("insert", "restore"):
        base = clean if mode == "insert" else changed
        for mask in p.variants(dose):
            for part in ("sum", "mlp", "both"):
                key = f"{mode}.{mask}.{part}"
                path = ("probes", dose, mode, mask, "paths", part)
                center = vectors(rows, *path, "output")
                controls = {
                    name + "." + sign: vectors(rows, *path, name, sign)
                    for name in ("input_null", "output_null")
                    for sign in ("plus", "minus")
                }
                paths = Counter(
                    int(a) * 4 + int(b) * 2 + int(c)
                    for a, b, c in zip(
                        clean["win"], base["win"], center["win"], strict=True
                    )
                )
                assert [paths[x] for x in range(8)] == frame["counts"][key]["paths"]
                for metric in ("margin", "win"):
                    start = base[metric]
                    n += compare(
                        frame["comparisons"][key][metric],
                        center[metric] - start,
                        {k: u[metric] - start for k, u in controls.items()},
                    )
    return n


def test_regrade_every_endpoint_and_reconstruct_the_registered_family(evidence):
    workers, report = evidence
    count = 0
    for i in range(24):
        ref = ".".join((p.PANELS[i // 8], *p.FRAMES[i % 8]))
        start = i // 8 * 96
        for k, end in p.TARGETS:
            rows = []
            for j, pair in enumerate(p.pairs()[start : start + 96]):
                side = int(pair[1].endswith(end))
                word = pair[side]
                assert word[-1] == end
                rows.append(
                    (
                        workers[j % 3][i],
                        2 * (j // 3) + side,
                        ord(word[-1 if i % 2 else 0]) - 33,
                    )
                )
            count += verify(report["frames"][f"{ref}.{k}.{end}"], rows, k)
    assert count == report["count"] == 63360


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


def test_recompute_all_quality_gates_before_accepting_a_sign(evidence):
    workers, report = evidence
    checked = 0
    for i in range(24):
        panel = p.PANELS[i // 8]
        ref = ".".join((panel, *p.FRAMES[i % 8]))
        start = i // 8 * 96
        parts = {}
        native = {}
        for letter in "AC":
            rows = []
            for j, pair in enumerate(p.pairs()[start : start + 96]):
                side = int(pair[1].endswith(letter))
                word = pair[side]
                rows.append(
                    (
                        workers[j % 3][i],
                        2 * (j // 3) + side,
                        ord(word[-1 if i % 2 else 0]) - 33,
                    )
                )
            native[letter] = vectors(rows, "native")["margin"]
            for worker in range(3):
                raw = workers[worker][i]
                ix = [row[1] for row in rows[worker::3]]
                assert len(ix) == 32
                parts[worker, letter] = raw, ix
        eligible = all(
            sum(vals > 0) >= 80
            and all(
                sum(block > 0) >= 17 and sum(block) > 0 for block in np.split(vals, 4)
            )
            for vals in native.values()
        )
        pulse = all(
            rotation_passes(np.asarray(raw["turns"]["pulse"])[ix])
            for raw, ix in parts.values()
        )
        for dose in p.DOSES:
            targets = [
                report["frames"][f"{ref}.{k}.{end}"]
                for k, end in p.TARGETS
                if k == dose
            ]
            ready = eligible and (dose != "pulse" or pulse)
            assert all(frame["valid"] == ready for frame in targets)
            for mode in p.CONTEXTS:
                for mask in p.variants(dose):
                    ok = dict.fromkeys(p.BRANCHES, ready)
                    for raw, ix in parts.values():
                        item = raw["probes"][dose][mode][mask]
                        target, noise, _ = np.asarray(item["rounding"])[ix].T
                        good = (
                            target @ target > 0
                            and noise @ noise <= 0.05**2 * (target @ target)
                            and rotation_passes(np.asarray(item["gram"])[ix])
                        )
                        for path in ok:
                            ok[path] = bool(
                                ok[path]
                                and good
                                and rotation_passes(
                                    np.asarray(item["paths"][path]["gram"])[ix]
                                )
                            )
                    for frame in targets:
                        for path, passed in ok.items():
                            arm = f"{mode}.{mask}.{path}"
                            for metric in ("margin", "win"):
                                assert (
                                    frame["comparisons"][arm][metric]["valid"] is passed
                                )
                                checked += 1
    assert checked == 6336
