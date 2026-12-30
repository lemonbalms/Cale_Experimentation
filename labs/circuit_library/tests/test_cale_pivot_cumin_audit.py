"""Rebuild all effects from ordered worker rows, including the paired BF16 correction gates."""

import hashlib
import json

import numpy as np
import pytest
from test_cale_pivot_clove_audit import intervals
from test_cale_pivot_lime_audit import rotation_passes
from test_cale_pivot_mint_audit import audit, metrics

from experiments.cale import pivot_cumin as p


def direct(jobs, i, fr):
    rows = [j["rows"][i] for j in jobs]
    words = p.pairs()[i // 4 * 96 : i // 4 * 96 + 96]
    letters = "AC" if i < 8 else "BD"
    fields = ("target", "partner", "gap", "strict", "margin")

    def read(*keys):
        values = rows
        for k in keys:
            values = [v[k] for v in values]
        arms = []
        for c in letters:
            t = np.array([ord(c if i % 2 else a[0]) - 33 for a, b in words])
            samples = np.array(
                [
                    values[n % 3][2 * (n // 3) + int(a[-1] != c)]
                    for n, (a, b) in enumerate(words)
                ]
            )
            s = metrics(samples, c, t)
            arms.append(np.stack([s[name] for name in fields], 1))
        return np.stack(arms, 1)

    base = read("live", "ref")
    eligible = True
    for margin in base[:, :, 4].T:
        eligible &= sum(margin > 0) >= 80 and all(
            sum(group > 0) >= 17 and sum(group) > 0 for group in np.split(margin, 4)
        )
    assert bool(eligible) == fr["baseline"]["eligible"]

    def check(z, stored):
        for j, c in enumerate(letters):
            for ix, field in enumerate(fields):
                v = z[:, j, ix]
                assert stored[c][field] == (v.sum() if field == "strict" else v.mean())
        ref = base[:, :, 3] > 0
        cur = z[:, :, 3] > 0
        assert stored["pairs"] == cur.all(1).sum()
        assert stored["lost"] == (ref & ~cur).sum()
        assert stored["gained"] == (cur & ~ref).sum()
        return z

    live = {k: check(read("live", k), row) for k, row in fr["live"].items()}

    def gate(k):
        matched = all(
            rotation_passes([g])
            for row in rows
            for side in row["geometry"][k]
            for g in side
        )
        assert matched == fr["geometry"][k]["matched"]
        return bool(eligible and matched)

    items, gates = {}, {}

    def add(prefix, changes):
        stacked = np.stack(changes, -1)
        for j, c in enumerate(letters):
            for ix, field in enumerate(fields):
                items[f"{prefix}.{c}.{field}"] = stacked[:, j, ix]
            items[f"{prefix}.{c}.dominance"] = abs(stacked[:, j, 1]) - abs(
                stacked[:, j, 0]
            )

    for edge, a, b in (
        ("R0", "empty", "rest"),
        ("U0", "empty", "only"),
        ("R1", "only", "ref"),
        ("U1", "rest", "ref"),
    ):
        gates[edge] = gate(edge)
        contrasts = []
        for dest in (b, edge + ".plus", edge + ".minus"):
            raw = rows[0]["crossed"][edge][dest]
            z = {k: read("crossed", edge, dest, k) for k in raw}
            assert np.array_equal(z["000"], live[a]) and np.array_equal(
                z["111"], live[dest]
            )
            if dest == b:
                for k, v in z.items():
                    check(v, fr["cube"][edge][k])
            total = live[dest] - live[a]
            s = {
                "total": total,
                "native": total + read("fixed", a) - read("fixed", dest),
            }
            for h in "01":
                off, gate_only, value_only, on = [
                    z[h + x] for x in ("00", "01", "10", "11")
                ]
                s.update(
                    {
                        "shared" + h: on - off,
                        "value" + h + "0": value_only - off,
                        "value" + h + "1": on - gate_only,
                        "gate" + h + "0": gate_only - off,
                        "gate" + h + "1": on - value_only,
                        "favor" + h: value_only - gate_only,
                    }
                )
            for j in ("116", "129"):
                s["only" + j] = z[j + "one"] - z["101"]
                s["without" + j] = z[j + "after"] - z[j + "before"]
                s["need" + j] = z["111"] - z[j + "after"] + z[j + "before"] - z["101"]
            s["specific"] = s["without129"] - s["without116"]
            contrasts.append(s)
        for k in contrasts[0]:
            add(edge + "." + k, [row[k] for row in contrasts])

    def pos(k):
        return np.array(
            [
                rows[j % 3]["positions"][k][2 * (j // 3) : 2 * (j // 3) + 2]
                for j in range(96)
            ]
        )

    original = pos("ref")
    difference = original[:, 0] - original[:, 1]
    signals = {}
    quality = {}
    changes = {}
    for k in ("h22", "h22.plus", "h22.minus", "h21", "h23"):
        actual = pos(k)
        err = original - actual
        common, split = err.mean(1), (err[:, 0] - err[:, 1]) / 2
        # Use the original dot-product order for the sign test. Check energy independently.
        signals[k] = {
            "projection": -2 * difference * split,
            "energy": split**2 - common**2,
        }
        assert np.allclose(signals[k]["energy"], -err[:, 0] * err[:, 1])
        assert np.isclose(
            fr["signal"][k]["projection"],
            signals[k]["projection"].sum() / sum(difference**2),
        )
        restored = {}
        for name in ("common", "split", "both"):
            restored[name] = check(read("early", k, name), fr["reset"][k][name])
            errors = []
            for j, r in enumerate(rows):
                labels = np.array([w[-1] for pair in words[j::3] for w in pair])
                for c in letters:
                    raw = np.asarray(r["precision"][k][name])[labels == c]
                    errors.append(
                        np.sqrt(sum((raw[:, 0] - raw[:, 1]) ** 2) / sum(raw[:, 0] ** 2))
                    )
            quality[k, name] = bool(max(errors) <= 0.02)
            assert quality[k, name] == fr["accuracy"][k][name]["good"]
            assert np.isclose(max(errors), fr["accuracy"][k][name]["max"])
        z = live[k]
        u, v, b = [restored[n] for n in ("common", "split", "both")]
        changes[k] = {
            "total": z - base,
            "common": u - z,
            "split": v - z,
            "both": b - z,
            "givenCommon": b - u,
            "givenSplit": b - v,
            "interaction": (b - u) - (v - z),
        }
    for a, b, c in (("h22", "h22.plus", "h22.minus"), ("near", "h21", "h23")):
        arms = ("h22", b, c)
        gates[a] = gate(a) if a == "h22" else bool(eligible)
        for k in ("energy", "projection"):
            items[a + "." + k] = np.stack([signals[z][k] for z in arms], 1)
        for treatment, required in {
            "total": [],
            "both": ["both"],
            "common": ["common"],
            "split": ["split"],
            "givenCommon": ["both", "common"],
            "givenSplit": ["both", "split"],
            "interaction": ["both", "split", "common"],
        }.items():
            label = a + "_" + treatment
            add(label, [changes[z][treatment] for z in arms])
            gates[label] = gates[a] and all(
                quality[k, d] for k in arms for d in required
            )
    assert gates == fr["gates"]
    return items, gates


@pytest.mark.skipif(
    not (p.ROOT / "pivot-cumin.json").exists()
    and not any((p.ROOT / "pivot-561").glob("cumin-*.json")),
    reason="requires private Qwen4 measurements",
)
def test_all_raw_rows_controls_and_held_out_effects():
    report = json.loads((p.ROOT / "pivot-cumin.json").read_bytes())
    assert report["spec"] == p.spec()
    jobs = []
    for j in range(3):
        name = f"pivot-561/cumin-{j}.json"
        buf = (p.ROOT / name).read_bytes()
        assert hashlib.sha256(buf).hexdigest() == report["hashes"][name]
        jobs.append(json.loads(buf))
    count = 0
    samples = (
        np.random.default_rng(p.SEED)
        .multinomial(96, [1 / 96] * 96, 10000)
        .astype(float)
    )
    for i, group in enumerate(("AC1", "AC2", "BD1", "BD2")):
        for m, cue in enumerate(("first", "last")):
            tag = group + "." + cue + "."
            a, s = direct(jobs, i * 4 + m, report["frames"][tag + "copy"])
            b, t = direct(jobs, i * 4 + m + 2, report["frames"][tag + "report"])
            count += audit(a, s, report["trials"][tag + "copy"])
            count += audit(b, t, report["trials"][tag + "report"])
            intervals(a, report["trials"][tag + "copy"], samples)
            intervals(b, report["trials"][tag + "report"], samples)
    assert count == report["tails"] == 113280
    for tag, items in report["panels"].items():
        for name, val in items.items():
            sides = {
                report["trials"][tag[:2] + n + tag[2:]]["verdict"][name]
                for n in ("1", "2")
            }
            assert val == (sides.pop() if len(sides) == 1 else 0)
    for tag, items in report["words"].items():
        for name, val in items.items():
            sides = {report["panels"][tag + "." + n][name] for n in ("copy", "report")}
            assert val == (sides.pop() if len(sides) == 1 else 0)
