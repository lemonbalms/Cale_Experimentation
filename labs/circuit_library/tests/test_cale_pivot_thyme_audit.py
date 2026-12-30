"""Audit the trial from unsorted native top tokens, never from report utilities."""

import hashlib
import json

import numpy as np
import pytest
from test_cale_pivot_lime_audit import blocks, rotation_passes, tail

from experiments.cale import pivot_thyme as p


def fetch(jobs, i, c, *, plan=p):
    rows = []
    offset = i // 8 * 96
    for j, pair in enumerate(plan.pairs()[offset : offset + 96]):
        idx = 2 * (j // 3) + int(pair[0][-1] != c)
        assert pair[idx % 2][-1] == c
        rows.append((jobs[j % 3][i], idx, ord(c if i % 2 else pair[0][0]) - 33))
    return rows


def tables(rows, letter):
    own = ord(letter) - 65
    other = own ^ 2
    scores = {}
    truth = np.asarray([target for _, _, target in rows])
    for k in rows[0][0]["scores"]:
        z = np.array([r["scores"][k][n] for r, n, _ in rows])
        answer = z[np.arange(96), np.minimum(truth - 32, 4)]
        correct = z[:, 5] == truth
        unique = z[:, 7] > z[:, 8]
        scores[k] = np.column_stack(
            (
                correct & unique,
                answer - np.where(correct, z[:, 8], z[:, 7]),
                (z[:, 5] == 32 + other) & unique,
                z[:, own] - z[:, other],
                z[:, own],
                z[:, other],
                z[:, 10],
                z[:, other] - z[:, 12],
            )
        )
    return scores


def effects(rows, letter, live):
    t = tables(rows, letter)
    result = {}
    variants = ("actual", "plus", "minus")
    fields = ("strict", "margin", "peer", "gap", "target", "partner", "rival", "other")
    for tag, origin, end in (("m0", "host", "write"), ("m1", "PT", "joint")):
        table = [t[end], t[tag + ".plus"], t[tag + ".minus"]]
        for j, label in enumerate(fields):
            result[tag + "." + label] = np.stack(
                [q[:, j] - t[origin][:, j] for q in table], 1
            )
    if live:
        for k in ("31a", "34m", "36a", "a", "m", "am", "early", "cut", "all"):
            for a, b in (
                ("live", "host"),
                ("P", "PT"),
                ("T", "PT"),
                ("PT", "PT"),
                ("joint", "joint"),
            ):
                for j, label in enumerate(fields):
                    result[k + "." + a + "." + label] = np.stack(
                        [t[f"{k}.{v}.{a}"][:, j] - t[b][:, j] for v in variants], 1
                    )
            for j, part in enumerate(("P", "T")):
                result[k + ".signal." + part] = np.asarray(
                    [
                        [r["align"][k + "." + v][n // 2][j][0] for v in variants]
                        for r, n, _ in rows
                    ]
                )
        for tag, a, b in (("via", "early", "cut"), ("extra", "all", "am")):
            for label in [k for k in result if k.startswith(a + ".")]:
                suffix = label[len(a) :]
                result[tag + suffix] = result[label] - result[b + suffix]
    return result


def match(jobs, i, check):
    ok = {}
    for k, geometry in check["geometry"].items():
        valid = True
        for job in jobs:
            for grams in job[i]["controls"][k]:
                valid &= rotation_passes(grams)
                for g in grams:
                    if np.any(g):
                        valid &= rotation_passes([g])
        assert geometry["matched"] == valid
        ok[k] = valid
    out = {k: ok[k] for k in ("m0", "m1")}
    for tag in ("31a", "34m", "36a", "a", "m", "am", "early", "cut", "all"):
        factors = [v for name, v in ok.items() if name.split(".")[0] == tag]
        if factors:
            out[tag] = all(factors)
    if "cut" in out:
        out["via"] = out["early"] and out["cut"]
        out["extra"] = out["all"] and out["am"]
    return out


def verify_votes(x, observed, valid):
    for sign, rec in zip((1, -1), observed, strict=True):
        accept = valid.copy()
        for i in range(3):
            v = x[:, :, 0] * sign
            if i:
                v -= np.abs(x[:, :, i])
            a = (v > 0).sum(0)
            b = (v < 0).sum(0)
            weak = np.min([np.sign(y).sum(0) for y in np.split(v, 4)], axis=0)
            probs = np.array(
                [tail(int(y + z), int(y)) for y, z in zip(a, b, strict=True)]
            )
            for name, val in (("yes", a), ("no", b), ("weak", weak), ("p", probs)):
                assert np.array_equal(val, np.array(rec[name])[:, i])
            accept &= (probs < 0.025 / 262144) & (weak > 0)
        assert np.array_equal(rec["pass"], accept)


def outcomes(rows, table):
    for k, s in table.items():
        z = np.array([r["scores"][k][n] for r, n, _ in rows])
        host = np.array([r["scores"]["host"][n][5] for r, n, _ in rows])
        actual = np.array([target for _, _, target in rows])
        assert s["ties"] == sum(z[:, 7] == z[:, 8])
        assert s["flips"] == sum(host != z[:, 5])
        assert s["strict"] == sum((z[:, 5] == actual) & (z[:, 7] > z[:, 8]))
        assert s["winners"] == {
            str(int(key)): int(sum(z[:, 5] == key)) for key in set(z[:, 5])
        }


def audit_timelines(batches, d):
    for n in range(8):
        label = ("AC1", "AC2", "BD1", "BD2")[n // 2] + "." + ("first", "last")[n % 2]
        for edge, channels in d["traces"][label].items():
            for k in ("P", "T"):
                sums = np.concatenate(
                    [np.asarray(bank[n][edge][k]) for bank in batches]
                )
                ref = channels[k]
                assert np.isclose(
                    ref["energy"], sums[:, 0].sum(), rtol=1e-12, atol=1e-10
                )
                assert np.allclose(
                    ref["shares"],
                    sums[:, 1:].sum(0) / sums[:, 0].sum(),
                    rtol=1e-12,
                    atol=1e-10,
                )
                assert np.array_equal(ref["positive"], (sums[:, 1:] > 0).sum(0))


def audit_signals(jobs, i, checks):
    for mode, record in checks["signals"].items():
        for j, path in enumerate(("P", "T")):
            for v, tag in enumerate(("actual", "plus", "minus")):
                bank = np.concatenate(
                    [np.asarray(job[i]["align"][mode + "." + tag]) for job in jobs]
                )
                dot, energy, shift = bank[:, j, :].sum(0)
                assert np.isclose(
                    dot / energy, record[path]["toward"][v], rtol=1e-12, atol=1e-12
                )
                assert np.isclose(
                    1 + (shift - 2 * dot) / energy,
                    record[path]["distance"][v] ** 2,
                    rtol=1e-12,
                    atol=1e-12,
                )


def audit_verdict(d):
    for key, decisions in d["paired"].items():
        c, cue = key.split(".")
        for name, value in decisions.items():
            signs = []
            for panel in (0, 8):
                for h in (0, 3):
                    i = panel + 16 * int(c in "BD") + 2 * h + int(cue == "last")
                    trial = d["frames"][str(i) + "." + c]
                    j = d["checks"][str(i)]["effects"].index(name)
                    pos, neg = trial["tests"]
                    vote = int(pos["pass"][j]) - int(neg["pass"][j])
                    signs.append(-vote if h == 3 and ".signal." not in name else vote)
            assert value == (signs[0] if len(set(signs)) == 1 else 0)


@pytest.mark.skipif(
    not (p.ROOT / "pivot-thyme.json").exists()
    and not any((p.ROOT / "pivot-545").glob("thyme-*.json")),
    reason="requires measured outcomes",
)
def test_all_paired_interventions_against_unsorted_worker_outputs():
    verify(p, "thyme", 545)


def verify(plan, key, number):
    d = json.loads((plan.ROOT / f"pivot-{key}.json").read_bytes())
    assert d["spec"] == plan.spec()
    jobs = []
    batches = []
    for j in range(3):
        k = f"pivot-{number}/{key}-{j}.json"
        buf = (plan.ROOT / k).read_bytes()
        assert hashlib.sha256(buf).hexdigest() == d["hashes"][k]
        raw = json.loads(buf)
        assert raw["tokens"] == d["tokens"][j] and raw["spec"] == d["spec"]
        for traces in raw["events"]:
            for terms in traces.values():
                for k in ("P", "T"):
                    x = np.asarray(terms[k])
                    assert np.allclose(x[:, 0], x[:, 1:].sum(1), atol=1e-8, rtol=1e-10)
        jobs.append(raw["rows"])
        batches.append(raw["events"])
    audit_timelines(batches, d)
    audit_verdict(d)
    count = 0
    for i in range(32):
        pair = "AC" if i < 16 else "BD"
        check = d["checks"][str(i)]
        both = [fetch(jobs, i, c, plan=plan) for c in pair]
        eligible = blocks(
            [
                [
                    ({"native": [z[:9] for z in r["scores"]["host"]]}, n, t)
                    for r, n, t in side
                ]
                for side in both
            ]
        )
        assert eligible == check["baseline"]["eligible"]
        ok = {k: eligible and v for k, v in match(jobs, i, check).items()}
        assert ok == check["gates"]
        audit_signals(jobs, i, check)
        names = check["effects"]
        allowed = np.array([ok[k.split(".")[0]] for k in names])
        for c, side in zip(pair, both, strict=True):
            frame = d["frames"][f"{i}.{c}"]
            raw = effects(side, c, i % 8 in (0, 1, 6, 7))
            assert set(raw) == set(names)
            x = np.stack([raw[k] for k in names], axis=1)
            assert np.array_equal(x.mean(0), frame["mean"])
            verify_votes(x, frame["tests"], allowed)
            outcomes(side, frame["outcomes"])
            count += 6 * len(names)
    assert d["tails"] == count == 94848
