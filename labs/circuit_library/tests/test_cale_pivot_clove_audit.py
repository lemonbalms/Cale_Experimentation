"""Reconstruct all factorial sign tests and recipient comparisons from worker order."""

import hashlib
import json

import numpy as np
import pytest
from test_cale_pivot_lime_audit import rotation_passes
from test_cale_pivot_mint_audit import audit, metrics

from experiments.cale import pivot_clove as p

ROUTES = (
    "live",
    "resetP",
    "pre38",
    "pre39",
    "preMLP",
    "fixedShared",
    "fixedGain",
    "fixedRouted",
    "P",
)


def direct(jobs, i, fr):
    group = i // 4
    pair = "AC" if group < 2 else "BD"
    rows = [j["rows"][i] for j in jobs]
    stems = p.pairs()[96 * group : 96 * (group + 1)]
    raw = {k: {} for k in rows[0]["scores"]}
    valid = True
    for c in pair:
        order = [
            (rows[n % 3], 2 * (n // 3) + int(a[-1] != c))
            for n, (a, b) in enumerate(stems)
        ]
        truth = np.array([ord(c if i % 2 else a[0]) - 33 for a, b in stems])
        for arm, values in raw.items():
            for route in ROUTES:
                z = np.array([r["scores"][arm][route][j] for r, j in order])
                for field, v in metrics(z, c, truth).items():
                    recorded = fr["results"][arm][c + "." + route][field]
                    assert recorded == (
                        v.sum() if field in ("peer", "strict") else v.mean()
                    )
                    if field in ("gap", "strict") or (
                        field == "margin" and route == "live"
                    ):
                        values[c + "." + route + "." + field] = v
            for name, left, right in (
                ("mlp38", "pre39", "pre38"),
                ("attn39", "preMLP", "pre39"),
                ("mlp39", "live", "preMLP"),
                ("routed39", "live", "fixedRouted"),
                ("shared39", "live", "fixedShared"),
                ("gain39", "live", "fixedGain"),
                ("viaP", "live", "resetP"),
            ):
                values[c + "." + name + ".gap"] = (
                    values[c + "." + left + ".gap"] - values[c + "." + right + ".gap"]
                )
        m = raw["ref"][c + ".live.margin"]
        valid &= sum(m > 0) >= 80 and all(
            sum(g > 0) >= 17 and sum(g) > 0 for g in np.split(m, 4)
        )
    assert bool(valid) == fr["baseline"]["eligible"]
    for arm, comparisons in fr["paired"].items():
        for k, counts in comparisons.items():

            def wins(which, k=k):
                return {
                    (j, c)
                    for c in pair
                    for j, v in enumerate(raw[which][c + "." + k + ".strict"])
                    if v
                }

            current = wins(arm)
            orig = wins("ref")
            assert counts == {
                "pairs": sum(all((j, c) in current for c in pair) for j in range(96)),
                "lost": len(orig - current),
                "gained": len(current - orig),
            }
    for j, s in enumerate("PT"):
        for arm, values in raw.items():
            a = np.array([rows[n % 3]["signals"][arm][n // 3][j] for n in range(96)])
            values["signal." + s] = a[:, 1]
            assert np.allclose(
                fr["signal"][arm][s],
                [a[:, 1].sum() / a[:, 0].sum(), np.sqrt(a[:, 2].sum() / a[:, 0].sum())],
            )
    contrasts = {
        "near": ("ref", "h22", "h21", "h23"),
        "h22": ("ref", "h22", "h22.plus", "h22.minus"),
    }
    interactions = {}
    for prefix, full in (("", "ref"), ("off", "h22")):
        empty, only, rest = [prefix + s for s in ("empty", "only", "rest")]
        for name, start, end in (
            ("R0", empty, rest),
            ("R1", only, full),
            ("U0", empty, only),
            ("U1", rest, full),
        ):
            key = prefix + name
            contrasts[key] = (start, end, key + ".plus", key + ".minus")
            interactions["cross" + name] = ("off" + name, name)
        interactions[prefix + "joint"] = (prefix + "R1", prefix + "R0")
    eligible = {"near": bool(valid)}
    y = {}
    for key, (base, *arms) in contrasts.items():
        if key != "near":
            ok = all(
                rotation_passes([g])
                for row in rows
                for side in row["geometry"][key]
                for g in side
            )
            assert ok == fr["geometry"][key]["matched"]
            eligible[key] = bool(valid and ok)
        for label, ref in raw[base].items():
            y[key + "." + label] = np.stack([raw[arm][label] - ref for arm in arms], 1)
    for key, (a, b) in interactions.items():
        eligible[key] = eligible[a] and eligible[b]
        for label in raw["ref"]:
            y[key + "." + label] = y[a + "." + label] - y[b + "." + label]
    assert eligible == fr["gates"]
    for arm in raw:
        errors = np.array([row["precision"][arm] for row in rows])
        assert np.allclose(fr["precision"][arm], np.sqrt((errors**2).sum((0, 1))))
    return y, eligible


def intervals(effects, trial, samples):
    """Check all paired percentiles with the two adjacent order statistics."""
    labels = trial["labels"]
    for start in range(0, len(labels), 96):
        names = labels[start : start + 96]
        block = np.stack([effects[k][:, 0] for k in names])
        ordered = block @ samples.T / 96
        ordered.partition((249, 250, 9749, 9750), axis=1)
        for side, lo, frac in [(0, 249, 0.975), (1, 9749, 0.025)]:
            expected = (1 - frac) * ordered[:, lo] + frac * ordered[:, lo + 1]
            assert np.allclose(
                trial["interval"][side][start : start + 96],
                expected,
                atol=1e-10,
                rtol=1e-10,
            )


@pytest.mark.skipif(
    not (p.ROOT / "pivot-clove.json").exists()
    and not any((p.ROOT / "pivot-557").glob("clove-*.json")),
    reason="requires private Qwen4 measurements",
)
def test_all_raw_rows_controls_and_held_out_effects():
    report = json.loads((p.ROOT / "pivot-clove.json").read_bytes())
    assert report["spec"] == p.spec()
    jobs = []
    for j in range(3):
        name = f"pivot-557/clove-{j}.json"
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
    assert count == report["tails"] == 82944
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
