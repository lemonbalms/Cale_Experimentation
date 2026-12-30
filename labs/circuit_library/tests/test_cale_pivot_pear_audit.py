"""Use raw endpoints to audit all rotation tests, signed offsets and verdicts."""

import hashlib
import json
from collections import defaultdict
from itertools import pairwise

import numpy as np
import pytest
from test_cale_pivot_lime_audit import blocks, compare, groups, rotation_passes

from experiments.cale import pivot_pear as p

pytestmark = pytest.mark.skipif(
    not (p.ROOT / "pivot-pear.json").exists()
    and not any((p.ROOT / "pivot-505").glob("pear-*.json")),
    reason="Local Qwen4 measurements required",
)


def evidence():
    record = json.loads((p.ROOT / "pivot-pear.json").read_bytes())
    jobs = []
    for j in range(3):
        key = f"pivot-505/pear-{j}.json"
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


def reflects(rows, g, k):
    src = "host" if k == "nt" else "switch"
    for part in groups(rows):
        sums = []
        for end in ("drop", "reverse"):
            sums.append(
                sum(
                    (
                        r["routes"][g]["scalar"][k + "_" + end][j]
                        - r["routes"][g]["scalar"][src][j]
                    )
                    ** 2
                    for r, j, _ in part
                )
            )
        a, b = sums
        if not (a > 0 and 0.95**2 * a <= b <= 1.05**2 * a):
            return False
    return True


def controls(rows, group, ctx):
    w = rows[0][0][0]["routes"][group]["weights"]
    weight_ok = (
        rotation_passes([w["gram"]])
        and 0.95**2 * w["ideal"] ** 2 <= w["gram"][0][0] <= 1.05**2 * w["ideal"] ** 2
        and w["remaining"] <= 0.05 * w["original"]
    )
    ok = {}
    for k in ctx["controls"]:
        valid = all(
            rotation_passes(
                [r["routes"][group]["controls"][k]["gram"][j] for r, j, _ in part]
            )
            for part in groups(rows)
        )
        assert valid == ctx["controls"][k]["matched"]
        ok[k] = valid and (weight_ok or not k.startswith("edit_"))
    for prefix in ("sw", "nt"):
        flip = reflects(rows, group, prefix)
        assert flip == ctx["reflection"][prefix]["matched"]
        ok[prefix + "_reverse"] &= flip
    return ok, weight_ok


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
        src = "host" if k.startswith("nt_") or "_nt_" in k else "switch"
        if k.startswith("edit_"):
            src = "edit_" + src + "_live"
        base = read(src)
        actual[k] = read(k) - base
        v = frame["behavior"][k]
        assert v["before"] == base[:, -1].sum()
        assert v["lost"] == sum(actual[k][:, -1] < 0)
        assert v["gained"] == sum(actual[k][:, -1] > 0)
        assert v["after"] - v["before"] == v["gained"] - v["lost"]
        for s in angle:
            nulls[s][k] = read(k, s) - base

    def subtract(key, a, b):
        ok[key] = ok[a] and ok[b]
        for x in (actual, *nulls.values()):
            x[key] = x[a] - x[b]

    for a, b in pairwise(["q25", "q50", "q75", "restore"]):
        subtract("inc_" + b, b, a)
    for name in ("sw", "nt"):
        for k in ("clip", "reverse"):
            subtract(name + "_vs_" + k, name + "_drop", name + "_" + k)
    for name in ("restore", "sw_drop", "nt_drop"):
        src = "host" if name == "nt_drop" else "switch"
        for matrix in ("edit", "original"):
            prefix = matrix + "_" + name + "_"
            subtract(prefix + "rms", prefix + "scale", prefix + "value")
            subtract(
                prefix + "gate",
                name if matrix == "original" else prefix + "live",
                prefix + "scale",
            )
        for t, (end, start) in {
            "value": ("value", None),
            "scale": ("scale", None),
            "live": ("live", None),
            "rms": ("scale", "value"),
            "gate": ("live", "scale"),
        }.items():
            orig = name if t == "live" else f"original_{name}_{t}"
            cut = f"edit_{name}_{t}"
            key = f"loss_{name}_{t}"
            ok[key] = ok[orig] and ok[cut]
            actual[key] = actual[orig] - actual[cut]
            for s in angle:
                source = f"{s}_{src}_live" if start is None else f"{s}_{name}_{start}"
                nulls[s][key] = actual[orig] + read(source) - read(f"{s}_{name}_{end}")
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
            valid, weight_ok = controls(rows, g, check)
            assert weight_ok == r["weights"][g]["valid"]
            for side, c in enumerate(panel[:2]):
                branch = r["frames"][case + "." + c]
                n, vals = verify(rows[side], g, valid, eligible, branch)
                count += n
                tag = ".".join((c, frame[2], g))
                frames[tag].append(branch["comparisons"])
                means[panel + "." + tag].append(vals)
    assert count == 226560 == r["count"]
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
