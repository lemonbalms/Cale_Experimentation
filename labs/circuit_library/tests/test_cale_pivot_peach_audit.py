"""Use raw endpoints to audit all rotation tests, signed offsets and verdicts."""

import hashlib
import json
from collections import defaultdict

import numpy as np
import pytest
from test_cale_pivot_lime_audit import blocks, compare, groups, rotation_passes

from experiments.cale import pivot_peach as p

pytestmark = pytest.mark.skipif(
    not (p.ROOT / "pivot-peach.json").exists()
    and not any((p.ROOT / "pivot-517").glob("peach-*.json")),
    reason="Local Qwen4 measurements required",
)


def evidence():
    record = json.loads((p.ROOT / "pivot-peach.json").read_bytes())
    jobs = []
    for j in range(3):
        key = f"pivot-517/peach-{j}.json"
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


def decode(raw):
    y = np.asarray(raw)
    a, b, c, _, e, _, g, h, u = (y[:, :, 1] - y[:, :, 0]).T
    return {
        "frozen": a - u,
        "live": h - u,
        "update": h - a,
        "rms": b - a,
        "gate": g - a,
        "joint": h - g - b + a,
        "rms_last": h - g,
        "gate_last": h - b,
        "gate_value": c - a,
        "gate_rms": e - a,
        "gate_joint": g - e - c + a,
        "rms_both": h - c,
        "gate_minus_rms": g - b,
    }


def paired(left, right):
    a, valid = left
    b, ok = right
    return (
        {s: {k: v - b[s][k] for k, v in m.items()} for s, m in a.items()},
        valid and ok,
    )


def cell(rows, g, mat, source):
    return [(row["routes"][g]["records"][mat + "_" + source], n) for row, n, _ in rows]


def test_reconstruct_every_paired_test_and_panel_from_workers():
    jobs, r = evidence()
    votes, means, forecasts = defaultdict(list), defaultdict(list), defaultdict(list)
    total = 0
    for i in range(0, 32, 2):
        panel = p.PANELS[i // 8]
        base = [[fetch(jobs, j, c) for c in panel[:2]] for j in (i, i + 1)]
        for g in ("c129", "c116"):
            for mat in ("original", "raw"):
                prefix = ".".join((panel, *p.FRAMES[i % 8][:2], g, mat))
                checks = r["checks"][prefix]
                grid = [{}, {}]
                for ix, q in enumerate(("first", "last")):
                    ok = blocks(base[ix])
                    assert checks["baseline"][q]["eligible"] == ok
                    for src in ("own", "cross", "opposite", "foreign"):
                        name = q + "." + src
                        back = ix == 0 and src == "cross"
                        rec = [
                            cell(rows, g, mat, "return" if back else src)
                            for rows in base[1 if back else ix]
                        ]
                        match = all(
                            rotation_passes([z["gram"][n] for z, n in part])
                            for part in groups(rec)
                        )
                        assert checks["geo"][name]["matched"] == match
                        for c, side, griditem in zip(panel[:2], rec, grid, strict=True):
                            v = {
                                s: decode([z[s][n] for z, n in side])
                                for s in ("rows", "plus", "minus", "precise")
                            }
                            griditem[name] = v, ok and match
                            tag = f"{panel}.{c}.{g}.{mat}.{name}"
                            forecasts[tag].append([z["prediction"][n] for z, n in side])
                for c, t in zip(panel[:2], grid, strict=True):
                    a, b, d, e = [
                        t[k]
                        for k in ("last.own", "last.cross", "first.cross", "first.own")
                    ]
                    for q in ("last", "first"):
                        t[q + ".own_minus_opposite"] = paired(
                            t[q + ".own"], t[q + ".opposite"]
                        )
                    t.update(
                        {
                            "cue.natural": paired(a, e),
                            "cue.context_last": paired(a, d),
                            "cue.context_first": paired(b, e),
                            "cue.scalar_last": paired(a, b),
                            "cue.scalar_first": paired(d, e),
                            "cue.interaction": paired(paired(a, b), paired(d, e)),
                        }
                    )
                    for name, (v, valid) in t.items():
                        tag = f"{c}.{g}.{mat}.{name}"
                        means[panel + "." + tag].append(v)
                        if name.endswith("foreign"):
                            continue
                        ver = r["frames"][prefix + "." + c + "." + name]
                        assert set(ver) == set(v["rows"])
                        for k, x in v["rows"].items():
                            assert ver[k]["valid"] == valid
                            total += compare(
                                ver[k], x, {s: v[s][k] for s in ("plus", "minus")}
                            )
                        votes[tag].append(ver)
    assert total == 139776 == r["count"]
    assert votes.keys() == r["counts"].keys()
    for tag, entries in votes.items():
        assert len(entries) == 8
        for s in ("pos", "neg"):
            assert r["counts"][tag][s] == {
                k: sum(z[k]["verdict"][s] for z in entries) for k in entries[0]
            }
    assert forecasts.keys() == r["calibration"].keys()
    assert means.keys() == r["panels"].keys()
    for tag, series in means.items():
        assert len(series) == 4
        obs = r["panels"][tag]
        ys = {}
        for k in series[0]["rows"]:
            ys[k] = np.concatenate([row["rows"][k] for row in series])
            precise = np.concatenate([row["precise"][k] for row in series])
            assert obs["intervals"][k][0] == pytest.approx(ys[k].mean(), abs=1e-11)
            assert obs["precise"][k] == pytest.approx(precise.mean(), abs=1e-11)
            assert obs["rms"][k] == pytest.approx(
                np.linalg.norm(ys[k]) / 384**0.5, abs=1e-11
            )
        if tag in forecasts:
            pred = np.ravel(forecasts[tag])
            cal = r["calibration"][tag]
            assert cal["opposing"] == sum(ys["frozen"] * ys["update"] < 0)
            assert cal["flip"] == sum(ys["frozen"] * ys["live"] < 0)
            for key, shift in (
                ("live", 0),
                ("frozen", 0),
                ("with_rms", ys["rms"]),
                ("with_gate", ys["gate"]),
                ("with_both", ys["update"]),
            ):
                obs = ys["frozen" if key == "frozen" else "live"]
                if np.any(obs):
                    rel = (sum((pred + shift - obs) ** 2) / sum(obs**2)) ** 0.5
                    assert cal[key]["relative"] == pytest.approx(rel)
                else:
                    assert cal[key]["relative"] is None
