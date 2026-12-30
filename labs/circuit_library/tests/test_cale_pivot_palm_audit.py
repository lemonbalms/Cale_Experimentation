"""Reconstruct the paired tests from original worker rows without the report reader."""

import hashlib
import json
from functools import lru_cache
from itertools import permutations
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_palm as p

pytestmark = pytest.mark.skipif(
    not (p.ROOT / "pivot-palm.json").exists()
    and not any((p.ROOT / "pivot-485").glob("palm-*.json")),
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
        "pass": prob < 0.025 / 32768 and min(blocks) > 0,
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
    report = json.loads((p.ROOT / "pivot-palm.json").read_bytes())
    workers = []
    for j in range(3):
        path = f"pivot-485/palm-{j}.json"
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


def test_prior_controls_and_signed_selection(evidence):
    jobs, report = evidence
    rank = [0.0] * 256
    for job in jobs:
        for i in (1, 3, 5, 7):
            for j, q in enumerate(job[i]["rank"]):
                rank[j] += q
    top = sorted(range(256), key=lambda j: (-rank[j], j))[:8]
    assert np.allclose(rank, report["ranking"]) and top == report["selected"]
    assert all(row["selected"] == top for job in jobs for row in job[8:])
    for bank in p.BANKS:
        for job in jobs:
            data = job[8]["geometry"]
            rows = [
                v
                for j, v in enumerate(data["routed"])
                if bank in ("all", "routed")
                or (bank == "eight" and j in top)
                or (bank == "others" and j not in top)
            ]
            if bank in ("shared", "all"):
                rows += data["shared"]
            stats = np.array(rows)
            valid = (
                rotation_passes(stats[:, :9].reshape(-1, 3, 3))
                and stats[:, 10].sum() <= 0.05**2 * stats[:, 9].sum()
                and 0.95**2 * stats[:, 9].sum()
                <= stats[:, 0].sum()
                <= 1.05**2 * stats[:, 9].sum()
            )
            assert report["parameters"][bank]["valid"] == bool(valid)


def decode(raw, truth, letter):
    a, _, c, _, first, top, _, best, next_best = raw
    gap = (a - c) * (1 if letter == "A" else -1)
    target = {32: a, 34: c}.get(truth, first)
    lead = target - (next_best if top == truth else best)
    return [gap, lead, float(lead > 0)]


def align(jobs, i):
    pairs = p.pairs()[i // 8 * 96 : i // 8 * 96 + 96]

    def get(letter):
        return [
            (jobs[j % 3][i], (j // 3) * 2 + int(a[-1] != letter))
            for j, (a, _) in enumerate(pairs)
        ]

    return get("A"), get("C"), [ord(a[0]) - 33 for a, _ in pairs]


def exposure(a, c, first, last):
    for j, rows in enumerate([a, c]):
        margins = []
        for idx, (r, k) in enumerate(rows):
            margins.append(
                decode(r["native"][k], 32 + j * 2 if last else first[idx], "AC"[j])[1]
            )
        if sum(m > 0 for m in margins) < 80:
            return False
        for block in np.reshape(margins, (4, 24)):
            if sum(block) <= 0 or sum(block > 0) < 17:
                return False
        for worker in range(3):
            subset = rows[worker::3]
            if not rotation_passes([r["gram"][k] for r, k in subset]):
                return False
            sq = np.square([r["step"][k] for r, k in subset]).sum(0)
            if not (sq[0] > 0 and sq[1] <= 0.05**2 * sq[0]):
                return False
    return True


def test_independent_signed_comparisons_and_geometry(evidence):
    jobs, report = evidence
    total = 0
    for i in range(8, 24):
        panel = p.PANELS[i // 8]
        a, c, first = align(jobs, i)
        key = ".".join((panel, *p.FRAMES[i % 8]))
        valid = exposure(a, c, first, i % 2)
        assert valid == report["geometry"][key]["valid"]
        for letter, own, other in (("A", a, c), ("C", c, a)):
            frame = report["frames"][key + "." + letter]
            tests = frame["tests_by_arm"]

            def read(rows, path, letter=letter, first=first, i=i):
                return np.asarray(
                    [
                        decode(
                            path(row)[idx],
                            ord(letter) - 33 if i % 2 else first[j],
                            letter,
                        )
                        for j, (row, idx) in enumerate(rows)
                    ]
                )

            def audit(name, v, x, y, ok, tests=tests, valid=valid):
                n = 0
                for j, m in enumerate(("pair", "margin", "win")):
                    rec = tests[name][m]
                    assert rec["valid"] == bool(ok and valid)
                    n += compare(rec, v[:, j], {"plus": x[:, j], "minus": y[:, j]})
                return n

            def edit(rows, mode, endpoint, bank, arm, read=read):
                return read(
                    rows,
                    lambda row: row["edits"][
                        ".".join((mode, str(endpoint), bank, arm))
                    ],
                )

            host = read(own, lambda r: r["native"])
            for bank in p.BANKS:
                total += audit(
                    "native." + bank,
                    *[host - edit(own, "held", 0, bank, s) for s in p.EDITS],
                    report["parameters"][bank]["valid"],
                )
            for mode in ("held", "moved"):
                grid = [
                    read(
                        other,
                        lambda r, j=j, mode=mode: r["grid"][mode]["scores"][str(j)],
                    )
                    for j in range(32)
                ]
                for path, (lo, hi) in p.PATHS.items():

                    def control(r, mode=mode, path=path):
                        return r["grid"][mode]["controls"][path]

                    ok = all(
                        rotation_passes([control(r)["gram"][j] for r, j in rows[k::3]])
                        for k in range(3)
                        for rows in [a, c]
                    )
                    plus, minus = [
                        read(other, lambda r, s=s, control=control: control(r)[s])
                        - grid[lo]
                        for s in ("plus", "minus")
                    ]
                    total += audit(
                        mode + "." + path, grid[hi] - grid[lo], plus, minus, ok
                    )
                for bank in p.BANKS:
                    ok = report["parameters"][bank]["valid"]
                    before = [grid[0] - edit(other, mode, 0, bank, s) for s in p.EDITS]
                    after = [grid[31] - edit(other, mode, 1, bank, s) for s in p.EDITS]
                    total += audit(mode + ".level." + bank, *after, ok)
                    total += audit(
                        mode + ".change." + bank,
                        *[u - v for u, v in zip(after, before, strict=True)],
                        ok,
                    )
    assert total == 31680 == report["count"]


def test_all_orders_reconstruct_attribution(evidence):
    jobs, report = evidence
    for index, panel in enumerate(("new1", "new2"), 1):
        for letter in "AC":
            for mode in p.DIRECT:
                # Direct path remains fixed on each edge, averaged over all stems.
                grid = np.zeros((32, 3))
                for i in range(index * 8 + 1, index * 8 + 8, 2):
                    a, c, _ = align(jobs, i)
                    for r, j in c if letter == "A" else a:
                        for k, v in r["grid"][mode]["scores"].items():
                            grid[int(k)] += decode(v[j], ord(letter) - 33, letter)
                effects = np.zeros((5, 3))
                for order in permutations(range(5)):
                    m = 0
                    for b in order:
                        effects[b] += grid[m + (1 << b)] - grid[m]
                        m += 1 << b
                for b, k in enumerate(("content", "routing", "shared", "gate", "gain")):
                    for l, q in enumerate(("pair", "margin", "win")):
                        got = report["intervals"][f"{panel}.{letter}.last"][
                            f"{mode}.share.{k}.{q}"
                        ]
                        assert got[0] == pytest.approx(
                            effects[b, l] / (120 * 384), abs=1e-10
                        )


def test_original_and_edited_endpoints(evidence):
    jobs, report = evidence
    for index, panel in enumerate(("new1", "new2"), 1):
        for letter in "AC":
            leads = report["intervals"][f"{panel}.{letter}.last"]
            cases = report["behavior"][f"{panel}.{letter}.last"]
            rows = [
                pair
                for i in range(8 * index + 1, 8 * index + 8, 2)
                for pair in align(jobs, i)[int(letter == "A")]
            ]

            def metric(x, letter=letter):
                return decode(x, ord(letter) - 33, letter)

            for direct in ("held", "moved"):
                original = np.array(
                    [
                        [
                            metric(row["grid"][direct]["scores"][j][k])
                            for j in ("0", "31")
                        ]
                        for row, k in rows
                    ]
                )
                for bank in p.BANKS:
                    edited = np.array(
                        [
                            [
                                metric(row["edits"][f"{direct}.{j}.{bank}.cut"][k])
                                for j in (0, 1)
                            ]
                            for row, k in rows
                        ]
                    )
                    shift = (edited - original).mean(0)
                    for idx, name in enumerate(("pair", "margin", "win")):
                        delta = leads[f"{direct}.change.{bank}.{name}"][0]
                        level = leads[f"{direct}.level.{bank}.{name}"][0]
                        assert shift[0, idx] == pytest.approx(delta - level, abs=1e-10)
                        assert shift[1, idx] == pytest.approx(-level, abs=1e-10)
                    counts = cases[direct + ".level." + bank]
                    diff = edited[:, 1, 2] - original[:, 1, 2]
                    assert (diff > 0).sum() == counts["gained"]
                    assert (diff < 0).sum() == counts["lost"]
