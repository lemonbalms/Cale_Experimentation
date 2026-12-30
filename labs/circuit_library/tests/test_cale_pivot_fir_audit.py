"""Reconstruct the paired tests from original worker rows without the report reader."""

import hashlib
import json
from collections import Counter
from functools import lru_cache
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_fir as p

pytestmark = pytest.mark.skipif(
    not (p.ROOT / "pivot-fir.json").exists()
    and not any((p.ROOT / "pivot-473").glob("fir-*.json")),
    reason="Local Qwen4 measurements required",
)
NAMES = ["S", "C", "CA", "margin", "win"]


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


def outcome(y, correct_id):
    a, _, c, _, f, first, second, v, w, protected, plus, minus = y
    intended = c if correct_id == 34 else f
    rival = max(
        [
            -np.inf if correct_id == 34 else c,
            -np.inf if first == correct_id else v,
            -np.inf if second == correct_id else w,
        ]
    )
    return (
        c - protected,
        c,
        c - a,
        intended - rival,
        float(intended > rival),
        c - plus,
        c - minus,
    )


@pytest.fixture(scope="module")
def evidence():
    report = json.loads((p.ROOT / "pivot-fir.json").read_bytes())
    workers = []
    for j in range(3):
        path = f"pivot-473/fir-{j}.json"
        content = (p.ROOT / path).read_bytes()
        assert hashlib.sha256(content).hexdigest() == report["hashes"][path]
        item = json.loads(content)
        assert item["tokens"] == report["tokens"][j] and item["spec"] == p.spec()
        workers.append(item["rows"])
    return workers, report


def test_first_96_old_items_replay_all_matched_endpoints(evidence):
    if not any((p.ROOT / "pivot-469").glob("beech-*.json")):
        pytest.skip("Requires the optional earlier 469 runs")
    workers, _ = evidence
    prev = json.loads((p.ROOT / "pivot-beech.json").read_bytes())
    assert prev["spec"] == p.old.spec()
    for j, worker in enumerate(workers):
        file = f"pivot-469/beech-{j}.json"
        raw = (p.ROOT / file).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == prev["hashes"][file]
        original = json.loads(raw)["rows"]
        for a, b in zip(worker[16:], original[:8], strict=True):
            for k in (
                "native",
                "operands",
                "columns",
                "calibration",
                "matrices",
                "restored",
            ):
                assert a[k] == b[k]
            for k in p.SOURCES:
                assert a["scores"][k] == b["scores"][k]
                assert a["changes"][k] == b["changes"][k]["operands"]
                assert a["repair"][k]["z0m0"]["logits"] == b["changes"][k]["live"]
                assert (
                    a["repair"][k]["pair"]["logits"]
                    == b["changes"][k]["repair"]["logits"]
                )
                for f in p.FACTORS:
                    z = a["cells"]["self." + f]["self." + k]
                    prev_z = b["changes"][k]["grid"][f]
                    assert z["logits"] == prev_z["logits"]
                    if k == "pulse":
                        assert (
                            z["gram"] == prev_z["gram"]
                            and z["rotated"] == prev_z["rotated"]
                        )


def verify(rows, frame, i):
    def values(*keys, prod=None):
        data = []
        for row, j, truth in rows:
            z = row
            for k in keys:
                z = z[k]
            data.append(outcome(z[j], truth) if prod is None else z[j][prod])
        return np.asarray(data).T

    entries = frame["comparisons"]
    seen = set()

    def score(label, triple, rot=(), opponent=None, j=None):
        x, plus, minus = triple
        controls = {
            "up.plus": plus if j is None else plus[j],
            "up.minus": minus if j is None else minus[j],
        }
        if label.endswith(".S"):
            controls.update({"row.plus": x[5], "row.minus": x[6]})
        if opponent is not None:
            controls["competing"] = opponent
        if rot:
            controls.update({"write.plus": rot[0], "write.minus": rot[1]})
        assert label not in seen
        seen.add(label)
        return controls

    def group(key, triples, rot=(), rival=None, metrics=NAMES):
        n = 0
        for metric in metrics:
            j = NAMES.index(metric)
            z = key + "." + metric
            cols = [v[j] for v in triples]
            controls = score(
                z,
                triples,
                [r[j] for r in rot],
                rival[0, j] if rival is not None else None,
                j,
            )
            n += compare(entries[z], cols[0], controls)
        return n

    def channel(key, triple, rival=None):
        name = key + ".P"
        controls = score(name, triple, opponent=rival[0] if rival is not None else None)
        return compare(entries[name], triple[0], controls)

    def rotations(path, baseline):
        return [values(*path, "rotated", k) - baseline for k in ("plus", "minus")]

    clean = values("native")
    live = [values("repair", s, "z0m0", "logits") for s in p.SOURCES]
    n = 0
    for arm in p.REPAIR:
        root = ("repair", "pulse", arm)
        arms = [values("repair", s, arm, "logits") for s in p.SOURCES]
        n += group(
            arm,
            np.subtract(arms, live),
            rotations(root, live[0]) if arm != "z0m0" else (),
        )
        count = Counter(
            int(a) * 4 + int(b) * 2 + int(c)
            for a, b, c in zip(clean[4], live[0][4], arms[0][4], strict=True)
        )
        record = frame["behavior"][arm]
        assert [count[k] for k in range(8)] == record["paths"]
        assert (
            record["recovered"] == count[5]
            and record["lost_previously_correct"] == count[6]
        )
        assert record["after"] == int(sum(arms[0][4]))
    for q in ("self", "other"):
        effects, products = {}, {}
        for base, factor in p.CELLS:
            name = base + "." + factor
            key = name + "." + q
            start = values("cells", name, "base")
            roots = [("cells", name, q + "." + s) for s in p.SOURCES]
            effects[name] = np.stack([values(*z, "logits") - start for z in roots])
            n += group(key, effects[name], rotations(roots[0], start))
            if factor == "pair":
                continue
            idx = 0 if factor == "58" else 1
            before = []
            for row, j, truth in rows:
                native = row["operands"][j][idx]
                other = row["twin"][j][idx]
                if base in ("act", "up"):
                    src = (
                        (other[0], native[1])
                        if base == "act"
                        else (native[0], other[1])
                    )
                    # Independent ties-to-even BF16 conversion using the exact ULP.
                    target = src[0] * src[1]
                    unit = 2.0 ** (np.frexp(target)[1] - 8)
                    val = round(target / unit) * unit
                elif base in ("direct", "attention"):
                    val = row["bases"][base][j][idx][2]
                else:
                    val = (native if base == "self" else other)[2]
                before.append(val)
            products[name] = np.stack(
                [values(*z, "product", prod=idx) - before for z in roots]
            )
            n += channel(key, products[name])
        for a, b in (("act", "up"), ("attention", "direct")):
            for factor in ("82", "pair"):

                def parts(table, first, second, factor=factor):
                    x, y, s, t = [
                        table[z + "." + factor]
                        for z in ("self", "other", first, second)
                    ]
                    return ((x + t) - (s + y)) * (0.5 if i % 2 == 0 else -0.5)

                for first, second in ((a, b), (b, a)):
                    part = "part." + first + "." + factor + "." + q
                    n += group(
                        part,
                        parts(effects, first, second),
                        rival=parts(effects, second, first),
                        metrics=["S", "C"],
                    )
                    if factor == "82":
                        n += channel(
                            part,
                            parts(products, first, second),
                            parts(products, second, first),
                        )
    assert seen == set(entries)
    return n


def test_all_registered_sign_tests_against_original_worker_rows(evidence):
    workers, report = evidence
    n = 0
    for i in range(24):
        name = ".".join((p.PANELS[i // 8], *p.FRAMES[i % 8]))
        rows = []
        start = 96 * (i // 8)
        for j, pair in enumerate(p.pairs()[start : start + 96]):
            side = int(pair[1].endswith("C"))
            word = pair[side]
            assert word.endswith("C")
            job = workers[j % 3]
            row = {**job[i], "twin": job[i ^ 1]["operands"]}
            rows.append((row, 2 * (j // 3) + side, ord(word[-1 if i % 2 else 0]) - 33))
        n += verify(rows, report["frames"][name], i)
    assert n == report["count"] == 78432
