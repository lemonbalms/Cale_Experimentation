"""Reconstruct the paired tests from original worker rows without the report reader."""

import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_olive as p

pytestmark = pytest.mark.skipif(
    not (p.ROOT / "pivot-olive.json").exists()
    and not any((p.ROOT / "pivot-493").glob("olive-*.json")),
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
    report = json.loads((p.ROOT / "pivot-olive.json").read_bytes())
    workers = []
    for j in range(3):
        path = f"pivot-493/olive-{j}.json"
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


def test_reconstruct_ranking_and_weight_interventions(evidence):
    jobs, r = evidence
    scores = np.zeros(512)
    for job in jobs:
        scores += sum(np.asarray(job[i]["rank"]) for i in (1, 3, 5, 7))
    assert np.allclose(scores, r["ranks"], rtol=0, atol=1e-12)
    rank = np.argsort(-scores, kind="stable").tolist()
    norms = np.array(r["norms"])
    eligible = np.ones(512, bool)
    eligible[rank[:32]] = False
    matches = []
    for col in rank[:8]:
        diffs = abs(norms - norms[col]) / norms[col]
        diffs[~eligible] = np.inf
        chosen = int(diffs.argmin())
        eligible[chosen] = False
        matches.append(chosen)

    assert r["selected"]["BD"] == rank[:8] and r["selected"]["BDmatch"] == matches
    assert r["selected"]["AC"] == [494, 58, 129, 138, 167, 365, 446, 308]
    assert r["selected"]["ACmatch"] == [244, 177, 286, 223, 381, 203, 396, 20]
    for k in ("AC", "BD"):
        assert r["selected"][k][:1] == r["selected"][k + "one"]
        assert r["selected"][k][1:] == r["selected"][k + "rest"]
    for job in jobs:
        assert all(q["selected"] == r["selected"] for q in job[8:])
        assert (norms == job[7]["norms"]).all()


def fetch(jobs, i, letter):
    offset = 96 * (i // 8)
    rows = []
    for j, pair in enumerate(p.pairs()[offset : offset + 96]):
        a = 2 * (j // 3) + int(pair[0][-1] != letter)
        assert pair[a % 2][-1] == letter
        rows.append((jobs[j % 3][i], a, ord(letter if i % 2 else pair[0][0]) - 33))
    return rows


def measure(raw, answer, letter):
    a, b, c, d, f, top, _, best, next_best = raw
    oriented = {"A": a - c, "B": b - d, "C": c - a, "D": d - b}
    gap = {32: a, 33: b, 34: c, 35: d}.get(answer, f) - (
        next_best if top == answer else best
    )
    return [oriented[letter], gap, float(gap > 0)]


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


def verify(items, letter, baseline, matched, result, summary):
    def read(group, arm, rotation=None):
        rows = []
        for row, n, answer in items:
            val = row[group][arm]
            if rotation:
                val = val[rotation]
            rows.append(measure(val[n], answer, letter))
        return np.array(rows)

    values = {key: read("values", key) for key in items[0][0]["values"]}
    start, end = values["start"], values["end"]
    for name in ("start", "end"):
        summary[name].append(values[name].mean(0))
    edges = {"full": (start, end)}
    for key in ("AC", "BD", "ACmatch", "BDmatch", "ACone", "BDone", "ACrest", "BDrest"):
        edges[key + ".open"] = (start, values[key + ".only"])
        edges[key + ".block"] = (values[key + ".except"], end)
        edges[key + ".cut"] = (values[key + ".zero"], end)
        if key.endswith(("one", "rest")):
            for source in ["s0", "s1", "s2", "s3", "attn", "all"]:
                label = key + "." + source
                edges[label] = (values[label], end)
    total = 0
    for name, (before, after) in edges.items():
        delta = after - before
        summary[name].append(delta.mean(0))
        changed = delta[:, 2]
        assert result["behavior"][name]["gained"] == sum(changed > 0)
        assert result["behavior"][name]["lost"] == sum(changed < 0)
        controls = {s: read("controls", name, s) - before for s in ("plus", "minus")}
        ok = baseline and matched[name]
        group, _, arm = name.partition(".")
        if group in ("AC", "BD"):
            key = group + "match." + arm
            controls["matched"] = edges[key][1] - edges[key][0]
            ok = ok and matched[key]
        for j, metric in enumerate(("pair", "margin", "win")):
            observed = result["comparisons"][name][metric]
            assert observed["valid"] == ok
            total += compare(
                observed, delta[:, j], {k: v[:, j] for k, v in controls.items()}
            )
            if group not in ("AC", "BD"):
                continue
            other = "AC" if group == "BD" else "BD"
            other_name = other + "." + arm
            alt = edges[other_name][1] - edges[other_name][0]
            rec = result["comparisons"][group + ".cross." + arm][metric]
            valid = ok and matched[other_name] and matched[other + "match." + arm]
            assert rec["valid"] == valid
            for sign, sgn in (("pos", 1), ("neg", -1)):
                test = record(sgn * delta[:, j] - abs(alt[:, j]))
                assert test == rec["tests"][sign]
                assert rec["verdict"][sign] == (
                    valid and test["pass"] and observed["verdict"][sign]
                )
                total += 1
    return total


def test_every_vote_and_replication(evidence):
    jobs, r = evidence
    total = 0
    summaries = defaultdict(lambda: defaultdict(list))
    passed = defaultdict(list)
    for i in range(8, 40):
        panel = p.PANELS[i // 8]
        rows = [fetch(jobs, i, c) for c in panel[:2]]
        key = ".".join([panel, *p.FRAMES[i % 8]])
        context = r["geometry"][key]
        eligible = blocks(rows)
        assert context["baseline"]["eligible"] == eligible
        control = {}
        for name, rec in context["controls"].items():
            control[name] = all(
                rotation_passes([x["controls"][name]["gram"][n] for x, n, _ in grp])
                for grp in groups(rows)
            )
            assert rec["matched"] == control[name]
        for c, items in zip(panel[:2], rows, strict=True):
            tag = c + "." + p.FRAMES[i % 8][2]
            result = r["frames"][key + "." + c]
            total += verify(
                items, c, eligible, control, result, summaries[panel + "." + tag]
            )
            passed[tag].append(result["comparisons"])
    assert total == r["count"] == 61056
    for tag, table in summaries.items():
        for name, values in table.items():
            for metric, mean in zip(
                ("pair", "margin", "win"), np.mean(values, axis=0), strict=True
            ):
                assert np.isclose(
                    r["intervals"][tag][name + "." + metric][0],
                    mean,
                    rtol=0,
                    atol=1e-12,
                )
    for tag, records in passed.items():
        assert len(records) == 8
        for metric, tests in r["repeated"][tag].items():
            for sign, names in tests.items():
                assert set(names) == {
                    k
                    for k in records[0]
                    if all(q[k][metric]["verdict"][sign] for q in records)
                }


def test_complete_vocabulary_counts(evidence):
    jobs, report = evidence
    for unit in ("AC", "BD"):
        for mode in ("sum", "cut", "joint"):
            rows = [r["mounts"][unit][mode] for job in jobs for r in job[8:]]
            summary = report["mounts"][unit][mode]
            assert len(rows) == 96 and summary["rows"] == 6144
            for key in ("states", "last", "scores", "changed"):
                assert summary[key] == np.array([r[key] for r in rows]).sum()
            err = np.array([r["error"] for r in rows])
            assert (
                summary["error"] == err.max() and summary["scores"] == (err == 0).sum()
            )
            assert all(r["width"] == report["width"] > 100000 for r in rows)
