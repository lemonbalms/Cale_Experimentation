"""Use raw endpoints to audit all rotation tests, signed offsets and verdicts."""

import hashlib
import json
from collections import defaultdict

import numpy as np
import pytest
from test_cale_pivot_lime_audit import blocks, compare, groups, rotation_passes

from experiments.cale import pivot_kiwi as p

pytestmark = pytest.mark.skipif(
    not (p.ROOT / "pivot-kiwi.json").exists()
    and not any((p.ROOT / "pivot-509").glob("kiwi-*.json")),
    reason="Local Qwen4 measurements required",
)


def evidence():
    record = json.loads((p.ROOT / "pivot-kiwi.json").read_bytes())
    jobs = []
    for j in range(3):
        key = f"pivot-509/kiwi-{j}.json"
        buf = (p.ROOT / key).read_bytes()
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


def controls(rows, group, ctx):
    ok = {}
    for k in ctx["controls"]:
        valid = all(
            rotation_passes(
                [r["routes"][group]["controls"][k]["gram"][j] for r, j, _ in part]
            )
            for part in groups(rows)
        )
        assert valid == ctx["controls"][k]["matched"]
        ok[k] = valid
    for arm in ("raw", "static", "gate", "local", "foreign"):
        valid = True
        for part in groups(rows):

            def get(name, part=part, arm=arm):
                return np.array(
                    [r["routes"][group]["weights"][arm][name][j] for r, j, _ in part]
                )

            gram = get("gram")
            ideal = sum(get("ideal") ** 2)
            valid &= bool(
                rotation_passes(gram)
                and ideal > 0
                and 0.95**2 * ideal <= gram[:, 0, 0].sum() <= 1.05**2 * ideal
                and sum(get("remaining") ** 2) <= 0.05**2 * ideal
            )
        assert ctx["weights"][arm]["valid"] == valid
        for stage in ("live", "frozen"):
            ok[arm + "_" + stage] &= valid
    return ok


def verify(items, g, active, eligible, frame):
    actual = {}
    angle = ("plus", "minus")
    nulls = {s: {} for s in angle}
    ok = active.copy()

    def read(key, rotation=None):
        vec = []
        for row, n, truth in items:
            branch = row["routes"][g]
            v = (
                branch["scores"][key]
                if rotation is None
                else branch["controls"][key][rotation]
            )[n]
            a, b, c, d, first, top, _, best, nxt, other = v
            target = {32: a, 33: b, 34: c, 35: d}.get(truth, first)
            lead = target - (nxt if truth == top else best)
            rec = row["native"][n]
            assert row["rival"][n] == (rec[6] if rec[5] == truth else rec[5])
            vec.append([c - a, d - b, target - other, lead, float(lead > 0)])
        return np.asarray(vec)

    for k in active:
        src = k.split("_")[0] + "_source"
        base = read(src)
        actual[k] = read(k) - base
        v = frame["behavior"][k]
        assert v["before"] == base[:, -1].sum()
        assert v["lost"] == sum(actual[k][:, -1] < 0)
        assert v["gained"] == sum(actual[k][:, -1] > 0)
        assert v["after"] - v["before"] == v["gained"] - v["lost"]
        for s in angle:
            nulls[s][k] = read(k, s) - base

    def effect(name, t, s):
        key = name + "_" + s if name != "original" else name
        return read(key + "_live" if t == "update" else key + "_" + t) - read(
            key + "_frozen" if t == "update" else key + "_source"
        )

    arms = ["raw", "static", "gate", "local", "foreign"]
    for arm in ["original", *arms]:
        k = arm + "_update"
        a, b = arm + "_live", arm + "_frozen"
        ok[k] = ok[a] and ok[b]
        for z in (actual, *nulls.values()):
            z[k] = z[a] - z[b]
    pairs = [("original", x) for x in arms] + [
        ("raw", "static"),
        ("static", "local"),
        ("raw", "gate"),
        ("gate", "local"),
        ("foreign", "local"),
    ]
    for left, right in pairs:
        for step in ("live", "frozen", "update"):
            k = f"{left}_vs_{right}_{step}"
            a, b = left + "_" + step, right + "_" + step
            ok[k] = ok[a] and ok[b]
            actual[k] = actual[a] - actual[b]
            for s in angle:
                nulls[s][k] = effect(left, step, s) - effect(right, step, s)
    assert set(actual) == set(frame["comparisons"])
    count = 0
    for name, measures in frame["comparisons"].items():
        for j, m in enumerate(("ca", "db", "fixed", "margin", "win")):
            test = measures[m]
            assert test["valid"] == bool(eligible and ok[name])
            count += compare(
                test, actual[name][:, j], {s: nulls[s][name][:, j] for s in angle}
            )
    return count, {k: v.mean(0) for k, v in actual.items()}


def test_check_every_threshold_and_gate_from_untouched_worker_files():
    jobs, r = evidence()
    count = 0
    frames, means = defaultdict(list), defaultdict(list)
    for i in range(32):
        panel = p.PANELS[i // 8]
        frame = p.FRAMES[i % 8]
        rows = [fetch(jobs, i, c) for c in panel[:2]]
        eligible = blocks(rows)
        for g in ("c129", "c116"):
            case = ".".join([panel, *frame, g])
            check = r["checks"][case]
            assert eligible == check["baseline"]["eligible"]
            valid = controls(rows, g, check)
            for side, c in enumerate(panel[:2]):
                branch = r["frames"][case + "." + c]
                n, vals = verify(rows[side], g, valid, eligible, branch)
                count += n
                tag = ".".join((c, frame[2], g))
                frames[tag].append(branch["comparisons"])
                means[panel + "." + tag].append(vals)
    assert count == 184320 == r["count"]
    for tag, records in frames.items():
        assert len(records) == 8
        for m, tests in r["repeated"][tag].items():
            for s, names in tests.items():
                assert set(names) == {
                    k
                    for k in records[0]
                    if all(item[k][m]["verdict"][s] for item in records)
                }
    for tag, group in means.items():
        assert len(group) == 4
        for k in group[0]:
            expected = np.mean([row[k] for row in group], 0)
            observed = [r["intervals"][tag][k + "." + m][0] for m in p.METRICS]
            np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-10)


def test_predictions_against_the_raw_logits_and_separate_allocation_formula():
    jobs, r = evidence()
    for tag, records in r["predictions"].items():
        panel, c, cue, g = tag.split(".")
        j = 2 if g == "c129" else 3
        data = [
            (row["routes"][g], n)
            for i in range(32)
            if p.PANELS[i // 8] == panel and p.FRAMES[i % 8][-1] == cue
            for row, n, _ in fetch(jobs, i, c)
        ]
        assert len(data) == 384
        for arm, rec in records.items():
            y = np.array([b["predictions"][arm][n] for b, n in data])
            np.testing.assert_allclose(y[:, 7], y[:, 8], atol=1e-10, rtol=1e-11)
            for q, k in enumerate(("norm", "gain_rms", "gate")):
                bit = 1 << q
                z = sum(
                    (y[:, mask + bit] - y[:, mask])
                    / (6 if mask.bit_count() == 1 else 3)
                    for mask in range(8)
                    if not mask & bit
                )
                assert rec["factors"][k] == pytest.approx(z.mean(), abs=1e-10)

            def gap(s, arm=arm, data=data, j=j):
                rows = np.array([b["scores"][arm + "_" + s][n] for b, n in data])
                return rows[:, j] - rows[:, j - 2]

            for stage in ("live", "frozen"):
                obs = gap(stage) - gap("source")
                err = y[:, 7] - obs
                sign = np.mean(np.sign(y[:, 7]) == np.sign(obs))
                power = sum(obs**2)
                passed = False
                if power:
                    rel = (sum(err**2) / power) ** 0.5
                    passed = bool(rel <= 0.2 and sign >= 0.85)
                    assert rec[stage]["relative"] == pytest.approx(rel)
                else:
                    assert rec[stage]["relative"] is None
                assert rec[stage]["sign"] == sign and rec[stage]["pass"] == passed
                assert rec[stage]["mae"] == pytest.approx(abs(err).mean())
