"""Audit the trial from unsorted native top tokens, never from report utilities."""

import hashlib
import json
from collections import defaultdict

import numpy as np
import pytest
from test_cale_pivot_lime_audit import blocks, groups, rotation_passes, tail

from experiments.cale import pivot_pecan as p


def fetch(jobs, i, c):
    rows = []
    offset = i // 8 * 96
    for j, pair in enumerate(p.pairs()[offset : offset + 96]):
        idx = 2 * (j // 3) + int(pair[0][-1] != c)
        assert pair[idx % 2][-1] == c
        rows.append((jobs[j % 3][i], idx, ord(c if i % 2 else pair[0][0]) - 33))
    return rows


def measures(raw, t, c):
    target = raw[min(t - 32, 4)]
    k = ord(c) - 65
    truth = raw[5] == t
    unique = raw[7] > raw[8]
    peer = raw[5] == 32 + (k ^ 2)
    return [
        truth and unique,
        target - raw[8 if truth else 7],
        unique and peer,
        raw[k] - raw[k ^ 2],
        0,
        truth,
        not unique,
        raw[5],
    ]


def trial(rows, path, c, summary, last):
    def get(route, key):
        return np.array(
            [
                measures(item["routes"][route]["scores"][key][idx], t, c)
                for item, idx, t in rows
            ],
            dtype=float,
        )

    host = get(path, "host")
    records = {"host": host}
    corners = ("skip", "write", "joint")
    start = [get("full", "actual." + k) if path == "cut" else host for k in corners]

    def all_win(a, b, d):
        j = 2 if last else 0
        return host[:, 0] * a[:, j] * b[:, 0] * d[:, j]

    prior = all_win(*start)
    control = []
    for v in ("actual", "plus", "minus"):
        keys = list(corners)
        wide = path in ("core", "full")
        if wide:
            keys.extend(["m1", "m2", "m3", "m4", "m5", "m6"])
        for k in keys:
            name = v + "." + k
            records[name] = get(path, name)
        now = [records[v + "." + k] for k in corners]
        entries = [x - y for x, y in zip(now, start, strict=True)]
        four = np.zeros_like(host)
        success = all_win(*now)
        four[:, 4] = success - prior
        entries.append(four)
        if wide:
            entries.extend(records[v + "." + k] - host for k in keys[3:] + ["skip"])

            def value(k):
                return records["actual." + k] if k != "host" else host

            reader = []
            for k in ["host", "skip", "joint", "m1"]:
                name = f"reader.{v}.{k}"
                records[name] = get(path, name)
                reader.append(records[name] - value(k))
                summary["flips"][k, v] += np.count_nonzero(
                    records[name][:, 7] != value(k)[:, 7]
                )
            entries += reader + [x - reader[0] for x in reader[1:]]
        summary["follow"][v] += int(sum(success))
        summary["stems"].setdefault(v, set(range(96))).intersection_update(
            np.flatnonzero(success)
        )
        control.append(entries)
    for k, a in records.items():
        summary["records"][k].append(a)
    return np.array(control).transpose(2, 1, 0, 3)[..., :5]


def matched(both, path):
    support = {"core": "02", "zero": "0", "two": "2", "three": "3", "cut": "02"}.get(
        path, "023"
    )
    for part in groups(both):
        m = np.array([r["routes"][path]["streams"][n] for r, n, _ in part])
        if not rotation_passes(m.sum(1)):
            return False
        for j in range(4):
            if str(j) not in support:
                assert not m[:, j].any()
            elif not rotation_passes(m[:, j]):
                return False
    return True


def votes(record, x, valid, parameter):
    assert valid == record["eligible"]
    for sign, stats in zip((1, -1), record["stats"], strict=True):
        required = np.ones((x.shape[1], 5), bool)
        for variant in range(3):
            v = sign * x[:, :, 0, :5]
            if variant:
                v -= np.abs(x[:, :, variant, :5])
            a, b = (v > 0).sum(0), (v < 0).sum(0)
            w = np.min([np.sign(chunk).sum(0) for chunk in np.split(v, 4)], axis=0)
            prob = np.array(
                [
                    [tail(int(y + n), int(y)) for y, n in zip(ar, br, strict=True)]
                    for ar, br in zip(a, b, strict=True)
                ]
            )
            for key, obs in (("yes", a), ("no", b), ("weak", w), ("p", prob)):
                assert np.array_equal(np.array(stats[key])[:, variant], obs)
            required &= (prob < 0.025 / 524288) & (w > 0)
        if not parameter and len(required) > 4:
            required[11:] = False
        assert np.array_equal(stats["pass"], required & valid)
    return 2 * 3 * x.shape[1] * 5


def audit_panel(panel, summary):
    assert panel["complete_stems"] == {k: len(v) for k, v in summary["stems"].items()}
    assert panel["n"] == 768 and panel["follow"] == summary["follow"]
    for (k, v), count in summary["flips"].items():
        assert panel["reader_flips"][k][("actual", "plus", "minus").index(v)] == count
    records = {k: np.concatenate(a) for k, a in summary["records"].items()}
    assert set(records) == set(panel["scores"])
    for k, a in records.items():
        s = panel["scores"][k]
        host = records["host"]
        assert s == {
            "correct": sum(a[:, 5]),
            "strict": sum(a[:, 0]),
            "margin": a[:, 1].mean(),
            "peer": sum(a[:, 2]),
            "gap": a[:, 3].mean(),
            "ties": sum(a[:, 6]),
            "flips": sum(a[:, 7] != host[:, 7]),
            "to_peer": sum(a[:, 2] * host[:, 0]),
        }


@pytest.mark.skipif(
    not (p.ROOT / "pivot-pecan.json").exists()
    and not any((p.ROOT / "pivot-533").glob("pecan-*.json")),
    reason="requires local measurements",
)
def test_rebuild_rotations_mixer_reader_top_tokens_and_every_signed_test():
    d = json.loads((p.ROOT / "pivot-pecan.json").read_bytes())
    assert d["spec"] == p.spec()
    jobs = []
    for j in range(3):
        name = f"pivot-533/pecan-{j}.json"
        buf = (p.ROOT / name).read_bytes()
        assert hashlib.sha256(buf).hexdigest() == d["hashes"][name]
        item = json.loads(buf)
        assert (
            item["job"] == j
            and item["spec"] == p.spec()
            and item["tokens"] == d["tokens"][j]
        )
        jobs.append(item["rows"])
    tally = defaultdict(list)
    n = 0
    for group, panel in enumerate(("AC1", "AC2", "BD1", "BD2")):
        for cue in ("first", "last"):
            param = rotation_passes([d["readers"][panel[:2]]["gram"]])
            for path in (
                "core",
                "zero",
                "two",
                "three",
                "plus3",
                "rest",
                "full",
                "cut",
            ):
                summary = {
                    "follow": defaultdict(int),
                    "stems": {},
                    "flips": defaultdict(int),
                    "records": defaultdict(list),
                }
                collected = []
                for frame in range(4):
                    i = group * 8 + frame * 2 + int(cue == "last")
                    rows = [fetch(jobs, i, c) for c in panel[:2]]
                    ok = blocks(rows)
                    geo = matched(rows, path)
                    checks = d["checks"][str(i)]
                    assert checks["baseline"]["eligible"] == ok
                    assert checks["geometry"][path]["matched"] == geo
                    assert checks["parameter"] == param
                    for c, items in zip(panel[:2], rows, strict=True):
                        delta = trial(items, path, c, summary, cue == "last")
                        collected.append(delta)
                        key = f"{c}.{cue}.{path}"
                        record = d["frames"][f"{i}.{key}"]
                        n += votes(record, delta, ok and geo, param)
                        tally[key].append([z["pass"] for z in record["stats"]])
                s = d["panels"][f"{panel}.{cue}.{path}"]
                audit_panel(s, summary)
                assert np.allclose(
                    s["mean"], np.concatenate(collected).mean(0), rtol=0, atol=1e-12
                )
    assert n == d["tails"] == 115200
    assert set(tally) == set(d["votes"])
    for key, z in tally.items():
        assert len(z) == 8 and np.array_equal(np.sum(z, 0), d["votes"][key])
