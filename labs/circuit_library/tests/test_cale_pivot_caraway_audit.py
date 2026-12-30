"""Rebuild 589 directly from the worker files and independent prompt order."""

import hashlib
import json

import numpy as np
import pytest
from test_cale_pivot_clove_audit import intervals
from test_cale_pivot_lime_audit import rotation_passes
from test_cale_pivot_mint_audit import audit

from experiments.cale import pivot_caraway as p


def gate(row, z, rot):
    matrices = row["host"][z]["gram"]
    anchor = matrices[0][0][0]
    for gram in matrices:
        g = np.array(gram)
        power = g[0, 0]
        if not (anchor > 0 and 0.95**2 * anchor <= power <= 1.05**2 * anchor):
            return False
        if rot:
            if not rotation_passes([g[:3, :3]]):
                return False
        elif any(
            not 0.95**2 * power <= peer <= 1.05**2 * power for peer in g.diagonal()[3:]
        ):
            return False
    return True


def ordered(jobs, i):
    for n in range(96):
        yield jobs[n // 2 % 3]["rows"][i + 6 * (n % 2)], 4 * (n // 6)


def collect(jobs, traces, i, frame, controls):
    cases = list(ordered(jobs, i))
    u = all(
        rotation_passes([gram])
        for job in traces
        for k in (i, i + 6)
        for pair in job["rows"][k]["geometry"]
        for gram in pair
    )
    events, mask = {}, {}
    for z, letter in enumerate("FMLN"):
        idx = 0 if i % 3 == 0 else 5 if i % 3 == 2 else None
        truth = np.array(
            [
                ord(
                    p.words(i + 6 * (n % 2))[n // 2][z][
                        idx if idx is not None else 2 + n % 2
                    ]
                )
                - 33
                for n in range(96)
            ]
        )
        assert ((truth == 33) == (z == i % 3)).all()
        answers = frame[letter]

        def read(*items, z=z):
            a = []
            for row, off in cases:
                x = row
                for k in items:
                    x = x[k]
                a.append(x[off + z])
            return np.array(a)

        def score(w, h, truth=truth):
            own = w[:, 5] == truth
            margin = w[:, 4] - np.where(own, w[:, 8], w[:, 7])
            return np.column_stack([w[:, 1], h, own & (w[:, 7] > w[:, 8]), margin])

        baseline = read("baseline")
        base = score(baseline, baseline[:, 1])
        assert answers["wins"] == [int(v.sum()) for v in np.split(base[:, 2], 4)]
        original = bool(
            sum(answers["wins"]) >= 80
            and min(answers["wins"]) >= 17
            and all(v.sum() > 0 for v in np.split(base[:, 3], 4))
        )
        assert bool(u) == answers["U"]["matched"] and original == answers["qualified"]
        d = []
        for arm in range(5):
            q = {}
            for key in p.ARMS:
                raw = read("arms", arm, key)
                q[key] = score(raw, read("high", arm, key))
                delta = base[:, 2] - q[key][:, 2]
                assert answers["moves"][key][arm] == [
                    int(sum(delta > 0)),
                    int(sum(delta < 0)),
                ]
            v = {k: q[k + "D"] - q[k + "B"] for k in ("HH", "HZ", "ZH", "full")}
            v["off223"] = v["HH"] - v["ZH"]
            v["off140"] = v["HH"] - v["HZ"]
            v["other"] = v["full"] - v["HH"]
            d.append(v)
        for fam, lo, hi in [("rot", 1, 2), ("peer", 3, 4)]:
            allowed = (
                original
                and u
                and all(
                    gate(j["rows"][i + offset], z, fam == "rot")
                    for j in jobs
                    for offset in (0, 6)
                )
            )
            for name in d[0]:
                tag = f"{letter}_{fam}_{name}"
                mask[tag] = bool(allowed)
                assert answers["gates"][tag] == bool(allowed)
                for j, metric in enumerate(("B", "B64", "strict", "margin")):
                    events[tag + "." + metric] = np.array(
                        [d[a][name][:, j] for a in (0, lo, hi)]
                    ).T
        cls = np.where(truth == 33, 1, -1)
        pred = read("prediction")
        hit = {
            "reader": np.sign(-pred) == cls,
            "product": pred * (read("products", "D") - read("products", "B"))[:, 1] > 0,
            "logit": pred * d[0]["HH"][:, 0] < 0,
            "always": cls < 0,
            "present": (cls > 0) == (z != 3),
        }
        for j, name in enumerate(("gate", "up")):
            v = controls[j]
            hit[name] = (
                np.sign(read("projection")[:, j] - v["threshold"]) == cls * v["sign"]
            )
        assert {
            k: [int(sum(x[n::2])) for n in (0, 1)] for k, x in hit.items()
        } == answers["reader"]["hits"]
        wrong = (baseline[:, 7] > baseline[:, 8]) & (
            (baseline[:, 5] == 33) != (truth == 33)
        )
        assert int(wrong.sum()) == answers["reader"]["incorrectClass"]
        assert int((wrong & hit["reader"]).sum()) == answers["reader"]["followTask"]
    return events, mask


def precision(records, highs, old, expected):
    counts = {label: [] for label in ("all", "tie", "opposite")}
    for row, values in zip(records, highs, strict=True):
        for j, x in enumerate(row["prediction"]):
            sign = -np.sign(x[0] if old else x)
            outcome = []
            for k in ("HH", "ZH", "HZ"):
                raw = row["arms"][0]
                a, b = k + "D", k + "B"
                outcome.extend(
                    [raw[a][j][1] - raw[b][j][1], values[a][j] - values[b][j]]
                )
            counts["all"].append((sign, outcome))
            if outcome[0] == 0:
                counts["tie"].append((sign, outcome))
            if sign * outcome[0] < 0:
                counts["opposite"].append((sign, outcome))
    for name, rows in counts.items():
        assert expected[name]["n"] == len(rows)
        for k in range(6):
            assert expected[name]["correct"][k] == sum(s * x[k] > 0 for s, x in rows)
            assert expected[name]["wrong"][k] == sum(s * x[k] < 0 for s, x in rows)
            assert expected[name]["zero"][k] == sum(x[k] == 0 for s, x in rows)


@pytest.mark.skipif(
    not (p.ROOT / "pivot-caraway.json").exists()
    and not any((p.ROOT / "pivot-589").glob("caraway-*.json")),
    reason="requires private scores",
)
def test_every_sign_interval_and_paired_readout():
    def read(path):
        return json.loads((p.ROOT / path).read_bytes())

    d = read("pivot-caraway.json")
    for k, sha in d["hashes"].items():
        assert hashlib.sha256((p.ROOT / k).read_bytes()).hexdigest() == sha
    t, v, a = [
        [read(f"pivot-{n}/{key}-{j}.json") for j in range(3)]
        for n, key in [(589, "trace"), (589, "caraway"), (585, "chervil")]
    ]
    older = [r for x in a for r in x["rows"]]
    current = [r for x in v for r in x["rows"]]
    precision(
        older, [h for x in v for h in x["precision"]], True, d["precision"]["prior"]
    )
    precision(
        current, [r["high"][0] for r in current], False, d["precision"]["current"]
    )
    samples = np.random.default_rng(778589).multinomial(96, [1 / 96] * 96, 10000)
    n = 0
    for panel in (0, 1):
        for w, word in enumerate(("state", "print")):
            for j, cue in enumerate(("first", "inner", "last")):
                key = f"{panel + 1}.{cue}.{word}"
                data, mask = collect(
                    v,
                    t,
                    12 * panel + 3 * w + j,
                    d["frames"][key],
                    d["controls"]["rows"],
                )
                n += audit(data, mask, d["trials"][key])
                intervals(data, d["trials"][key], samples)
    assert n == d["tails"] == 16128
    for cue, staff in d["words"].items():
        for k, val in staff.items():
            votes = {
                r["verdict"][k]
                for key, r in d["trials"].items()
                if key.split(".")[1] == cue
            }
            assert val == (votes.pop() if len(votes) == 1 else 0)
