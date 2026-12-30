"""Reconstruct the paired tests from original worker rows without the report reader."""

import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_teak as p

pytestmark = pytest.mark.skipif(
    not (p.ROOT / "pivot-teak.json").exists()
    and not any((p.ROOT / "pivot-489").glob("teak-*.json")),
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
    report = json.loads((p.ROOT / "pivot-teak.json").read_bytes())
    workers = []
    for j in range(3):
        path = f"pivot-489/teak-{j}.json"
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
    assert r["selected"] == {
        "one": rank[:1],
        "eight": rank[:8],
        "wide": rank[:32],
        "match": matches,
    }
    for job in jobs:
        assert all(q["selected"] == r["selected"] for q in job[8:])
        assert (norms == job[7]["norms"]).all()
        for key, rec in job[8]["geometry"].items():
            norm = np.linalg.norm(norms[r["selected"][key.split(".")[0]]])
            ideal = norm if key.endswith(".cut") else rec["original"]
            ok = (
                0.95**2 * ideal**2 <= rec["gram"][0][0] <= 1.05**2 * ideal**2
                and rec["remaining"] <= 0.05 * rec["original"]
                and rotation_passes([rec["gram"]])
            )
            assert bool(ok) == r["parameters"][key]["valid"]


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


def exposure(rows):
    for block in groups(rows):
        if not rotation_passes([r["gram"][n] for r, n, _ in block]):
            return False
        sq = np.square([r["step"][n] for r, n, _ in block]).sum(0)
        if sq[0] <= 0 or sq[1] > 0.05**2 * sq[0]:
            return False
    return True


def check_frame(items, letter, bg, report, frame, base, controls, summary):
    def raw(path):
        return np.asarray(
            [
                measure(path(r["contexts"][bg])[j], truth, letter)
                for r, j, truth in items
            ]
        )

    def read(k):
        return raw(lambda r: r["scores"][k])

    scores = {"start": read("start"), "end": read("end")}
    nulls = {}
    observed = {}

    def edge(label, left, right):
        observed[label] = right - left
        nulls[label] = {
            s: raw(lambda r, s=s: r["controls"][label][s]) - left
            for s in ("plus", "minus")
        }

    edge("full", scores["start"], scores["end"])
    for k in ("one", "eight", "wide", "match"):
        a, b = scores["start"], scores["end"]
        prod, omit, act, up = [
            read(k + "." + x) for x in ("only", "except", "act", "up")
        ]
        for label, left, right in [
            ("open", a, prod),
            ("block", omit, b),
            ("act", a, act),
            ("up", a, up),
            ("actLast", up, prod),
            ("upLast", act, prod),
        ]:
            edge(k + "." + label, left, right)
        for mode in ("cut", "axis"):
            key = k + "." + mode
            data = {"level": {}, "change": {}}
            for arm in ("edit", "plus", "minus"):
                path = key + "." + arm
                x = raw(lambda r, path=path: r["weights"][path]["start"])
                z = raw(lambda r, path=path: r["weights"][path]["end"])
                data["level"][arm] = b - z
                data["change"][arm] = (b - z) - (a - x)
                if arm == "edit":
                    diff = z[:, 2] - b[:, 2]
                    counts = frame["behavior"][key + ".level"]
                    assert (
                        sum(diff > 0) == counts["gained"]
                        and sum(diff < 0) == counts["lost"]
                    )
                    summary[key + ".startShift"].append((x - a).mean(axis=0))
                    summary[key + ".endShift"].append((z - b).mean(axis=0))
            for suffix, v in data.items():
                name = key + "." + suffix
                observed[name] = v.pop("edit")
                nulls[name] = v
                controls[name] = report["parameters"][key]["valid"]
    for name in ("open", "block", "cut.change", "axis.change"):
        nulls["eight." + name]["matched"] = observed["match." + name]
        controls["eight." + name] &= controls["match." + name]
    total = 0
    for name, value in observed.items():
        summary[name].append(value.mean(axis=0))
        for j, metric in enumerate(("pair", "margin", "win")):
            item = frame["comparisons"][name][metric]
            assert item["valid"] == bool(base and controls[name])
            total += compare(
                item, value[:, j], {k: v[:, j] for k, v in nulls[name].items()}
            )
    return total


def test_rebuild_every_vote_gate_and_mean(evidence):
    jobs, report = evidence
    total = 0
    summaries = defaultdict(lambda: defaultdict(list))
    for i in range(8, 40):
        panel = p.PANELS[i // 8]
        rows = [fetch(jobs, i, letter) for letter in panel[:2]]
        for bg in (
            ("native", "bridge", "axis") if i < 24 and i % 2 else ("native", "bridge")
        ):
            prefix = ".".join((panel, *p.FRAMES[i % 8], bg))
            frame = report["geometry"][prefix]
            valid = blocks(rows) and (bg != "axis" or exposure(rows))
            assert valid == frame["valid"]
            controls = {}
            for key, v in frame["controls"].items():
                controls[key] = all(
                    rotation_passes(
                        [
                            r["contexts"][bg]["controls"][key]["gram"][j]
                            for r, j, _ in block
                        ]
                    )
                    for block in groups(rows)
                )
                assert controls[key] == v["matched"]
            for letter, items in zip(panel[:2], rows, strict=True):
                group = ".".join((panel, letter, p.FRAMES[i % 8][2], bg))
                total += check_frame(
                    items,
                    letter,
                    bg,
                    report,
                    report["frames"][prefix + "." + letter],
                    valid,
                    controls.copy(),
                    summaries[group],
                )
    assert total == 109728 == report["count"]
    for group, stats in summaries.items():
        for key, values in stats.items():
            assert len(values) == 4
            for name, value in zip(
                ("pair", "margin", "win"), np.mean(values, axis=0), strict=True
            ):
                assert value == pytest.approx(
                    report["intervals"][group][key + "." + name][0], abs=1e-10
                )


def test_readout_requires_all_eight_repetitions(evidence):
    _, report = evidence
    for tag, metrics in report["repeated"].items():
        letter, cue, bg = tag.split(".")
        pair = "AC" if letter in "AC" else "BD"
        keys = [
            f"{pair}{j}.{v}.{w}.{cue}.{bg}.{letter}"
            for j in (1, 2)
            for v in ("copy", "report")
            for w in ("Answer", "Reply")
        ]
        for metric, signs in metrics.items():
            for sign, passed in signs.items():
                expect = set.intersection(
                    *[
                        {
                            k
                            for k, x in report["frames"][key]["comparisons"].items()
                            if x[metric]["verdict"][sign]
                        }
                        for key in keys
                    ]
                )
                assert set(passed) == expect
