"""Independently reconstruct discovery and every paired test from worker rows."""

import hashlib
import json
from functools import lru_cache
from math import comb

import numpy as np
import pytest

from experiments.cale import lab_plan
from experiments.cale import pivot_juniper as p
from experiments.cale import pivot_juniper_data as d

pytestmark = pytest.mark.skipif(
    not (p.ROOT / "pivot-juniper.json").exists()
    and not any((p.ROOT / "pivot-465").glob("juniper-*.json")),
    reason="Run the local Qwen4 protocol to generate measurements",
)


@lru_cache(maxsize=500)
def exact(n, s):
    return sum(comb(n, k) for k in range(s, n + 1)) / 2**n


def recalc(x):
    v = np.sign(x).astype(int)
    assert len(v) == 96
    pos, neg = int((v == 1).sum()), int((v == -1).sum())
    prob = exact(pos + neg, pos)
    blocks = [int(sum(v[i : i + 24])) for i in range(0, 96, 24)]
    return {
        "for": pos,
        "against": neg,
        "p": prob,
        "blocks": blocks,
        "pass": min(blocks) > 0 and prob < 0.025 / 32768,
    }


@pytest.fixture(scope="module")
def archive():
    report = json.loads((p.ROOT / "pivot-juniper.json").read_bytes())
    jobs = []
    for j in range(3):
        k = f"pivot-465/juniper-{j}.json"
        raw = (p.ROOT / k).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == report["hashes"][k]
        job = json.loads(raw)
        assert job["tokens"] == report["tokens"][j] == d.TOKENS[j]
        jobs.append(job["rows"])
    return report, jobs


def test_selection_and_seals(archive):
    report, jobs = archive
    scores = []
    for offset, sign in enumerate([1, -1]):
        grid = np.array(
            [
                [[row[i]["screen"][k] for row in jobs] for i in range(offset, 8, 2)]
                for k in ("remove", "open")
            ]
        )
        scores.append((sign * grid.sum(2) / 96).min(axis=(0, 1)))
    scores.append(np.minimum(*scores))
    found = {}
    for key, v in zip(["first", "last", "joint"], scores, strict=True):
        np.testing.assert_array_equal(report["selection"]["worst"][key], v)
        best = np.argsort(-v, kind="stable")[:8].tolist()
        found[key] = best[:1]
        found[key + "8"] = best
    a, b = map(set, [found["first8"], found["last8"]])
    found.update(
        overlap=sorted(a & b), first_only=sorted(a - b), last_only=sorted(b - a)
    )
    assert found == report["selection"]["sets"]
    assert report["selected"] == lab_plan.digest(report["selection"])
    # The three independent worker logs agreed before the first holdout intervention.
    assert (
        report["selected"]
        == "373fb7798b3980657a04e179c559406183039b47467c6ec00244e3b05325d0e3"
    )
    for job in jobs:
        assert all(row["selected"] == report["selected"] for row in job[8:16])
        with pytest.raises(ValueError, match="panel inventory"):
            d.validate(job[8], 0)
        row = job[8]
        cell = row["channels"]["both"]["pulse"]["scores"]["native"][0]
        original = cell[0]
        try:
            cell[0] += 1
            with pytest.raises(ValueError, match="baseline scores"):
                d.validate(row, 8)
        finally:
            cell[0] = original


def right(jobs, i):
    for j, pair in enumerate(p.pairs()[96 * (i // 8) : 96 * (i // 8 + 1)]):
        side = int(pair[0].endswith("A"))
        yield jobs[j % 3][i], 2 * (j // 3) + side, pair[side]


def reconstruct(rows, path, k):
    terms = {}
    for cell in p.CELLS:
        v = np.array(
            [row["channels"][path][k]["scores"][cell][ix] for row, ix, _ in rows]
        )
        terms[cell] = v[:, 0] - v[:, 1:].T
    native = terms.pop("native")
    values = {k: v - native for k, v in terms.items()}
    out = {q: values[q] for q in ("product", "both", "gate")}
    out["gate_last"] = out["both"] - out["product"]
    for key in p.PICKS:
        prefix = key + "."
        opened, omit, act, up = (
            values[prefix + q] for q in ("open", "omit", "act", "up")
        )
        out.update(
            {
                prefix + "open": opened,
                prefix + "remove": out["product"] - omit,
                prefix + "act": act,
                prefix + "up": up,
                prefix + "interaction": opened - (act + up),
                prefix + "act_minus_up": act - up,
            }
        )
    return out, values


def test_all_channel_signs_and_rotations(archive):
    report, jobs = archive
    n = 0
    for i, frame in enumerate(p.FRAMES, 8):
        rows = list(right(jobs, i))
        assert all(word.endswith("C") for _, _, word in rows)
        record = report["frames"][".".join(frame)]
        for path in p.PATHS:
            arms = {k: reconstruct(rows, path, k) for k in p.SOURCES}
            for k in p.SWAPS:
                stat = record["arms"][k + "." + path]
                changes, all_values = arms[k]
                for name, (v, plus, minus) in changes.items():
                    assert stat["estimates"][name]["mean"] == float(v.mean())
                    controls = {
                        "zero": np.zeros(96),
                        "row.plus": plus,
                        "row.minus": minus,
                    }
                    for side in ("plus", "minus"):
                        controls["up." + side] = arms[k + "." + side][0][name][0]
                        if name.endswith(".open"):
                            controls["down." + side] = all_values[name[:-4] + side][0]
                    for label, s in [("positive", 1), ("negative", -1)]:
                        for q, x in controls.items():
                            assert (
                                recalc(s * v - np.abs(x))
                                == stat["tests"][f"{name}.{label}.{q}"]
                            )
                            n += 1
    assert n == 19712


def measure(rows, k, cue, report):
    edits = ["original", "protected", "half", "plus", "minus"]
    out = {}
    for edit in edits:
        raw = []
        for row, ix, w in rows:
            ix_x = ord(next(q for q in w[-2:] if q != "C")) - 65
            x = row["alphabet"][k][ix][ix_x]
            score = row["readout"][k]["native" if k == p.NATIVE else "live"][edit][ix]
            target = ord(w[0 if cue == "first" else -1]) - 33
            a, _, v, u = score[-4:]
            rival = u if a == target else v
            prior = score[2] if w[-2] == "C" else x
            raw.append([score[2] - x, int(a == target and v > u), int(prior == rival)])
        gap, win, prior = np.array(raw).T
        if edit == "original":
            baseline = win
        lost = win < baseline
        out[edit] = (gap, win, lost * (2 * prior - 1))
        r = report[edit]
        assert [
            r[q] for q in ("wins", "losses", "rescues", "lost_with_penultimate")
        ] == [sum(win), sum(lost), sum(win > baseline), sum(lost * prior)]
    return out


def test_paired_transpositions_and_all_order_signs(archive):
    report, jobs = archive
    order = report["order"]
    n = 0
    for i in range(8, 16, 2):
        prefix = ".".join(p.FRAMES[i - 8][:2])
        for k in (p.NATIVE, "pulse"):
            v = {}
            for j, cue in enumerate(("first", "last")):
                result = order["frames"][prefix + "." + cue + "." + k]
                a, b = [
                    measure(list(right(jobs, i + j + offset)), k, cue, result[tag])
                    for tag, offset in (("XC", 0), ("CX", 8))
                ]
                for key in a:
                    v[cue + "." + key + ".order"] = a[key][0] - b[key][0]
                for tag, q in (("XC", a), ("CX", b)):
                    for ii, key in enumerate(("dose", "wins")):
                        v[cue + "." + tag + "." + key] = (
                            q["half"][ii] - q["protected"][ii]
                        )
                    for key in q:
                        if key != "original":
                            v[f"{cue}.{tag}.{key}.rival"] = q[key][2]
            for key in a:
                v[key + ".last_first"] = (
                    v["last." + key + ".order"] - v["first." + key + ".order"]
                )
            for key, x in v.items():
                assert {"positive": recalc(x), "negative": recalc(-x)} == order[
                    "tests"
                ][prefix + "." + k][key]
                n += 2
    assert n == 624 and report["count"] == n + 19712


def test_joint_decisions_require_every_worker_ending_and_wording(archive):
    report, jobs = archive
    for arm, results in report["joint"].items():
        swap, path = arm.split(".")
        for key in p.PICKS:
            for j, cue in enumerate(("first", "last")):
                direction = "negative" if j else "positive"
                passed = []
                for i in range(8 + j, 16, 2):
                    frame = report["frames"][".".join(p.FRAMES[i - 8])]
                    stat = frame["arms"][arm]
                    matched = True
                    for job in jobs:
                        state = job[i]["channels"][path][swap]
                        gram = np.asarray(state["rotations"][key])
                        for g in gram.reshape(32, 2, 3, 3).sum(0):
                            lengths = np.sqrt(g.diagonal())
                            if not lengths.min() > 0:
                                matched = False
                                continue
                            ratio = lengths[1:] / lengths[0]
                            cos = g[0, 1:] / (lengths[0] * lengths[1:])
                            if max(abs(cos).max(), abs(ratio - 1).max()) > 0.05:
                                matched = False
                    assert matched == stat["geometry"][key]["group"]["matched"]
                    votes = [
                        rec["pass"]
                        for name, rec in stat["tests"].items()
                        if name.startswith(
                            (f"{key}.open.{direction}.", f"{key}.remove.{direction}.")
                        )
                    ]
                    assert len(votes) == 12
                    passed.append(matched and stat["valid"] and all(votes))
                assert all(passed) == results[key][cue]
            assert results[key]["both"] == (
                results[key]["first"] and results[key]["last"]
            )
