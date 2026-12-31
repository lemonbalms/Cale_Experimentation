"""Analytic controls and a separate raw enumeration for the BF16 readout study."""

import json
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_alphabet as p
from experiments.cale import pivot_alphabet_report as r
from experiments.cale import pivot_alphabet_verify as verify


def fixture():
    y = {}
    for e in p.STATES:
        gain = {"cut": 0, "only": 1}.get(e, 1)
        for q, k, v in p.CORNERS:
            scores = np.zeros((96, 8))
            signal = (
                q
                * (k == "all")
                * ((2 if v in ("late", "all") else 0) + int(v in ("no_late", "all")))
            )
            scores[:, 0] = scores[:, 4] = gain * (5 - signal)
            y[p.arm(e, q, k, v)] = scores
    return y


def test_weight_path_passes_only_if_loss_retention_and_controls_pass():
    y = fixture()
    for k, x in r.effects(y, "restore").items():
        assert np.all(x == {"put": 2, "back": 2, "whole": 3, "gap": 5, "margin": 5}[k])
    out, _ = r.measure(y, True)
    assert all(v["confirmed"] for v in out["judgments"].values())
    assert out["events"]["cut"]["native"]["lost"] == 96
    assert not any(v["confirmed"] for v in r.measure(y, False)[0]["judgments"].values())
    for state in ("scaled", "only"):
        y = fixture()
        for z in p.CORNERS:
            y[p.arm(state, *z)] = y[p.arm("cut", *z)]
        out, _ = r.measure(y, True)
        assert not out["judgments"]["put"]["confirmed"]
        assert out["judgments"]["put"]["majority"] == (state == "scaled")


def test_activation_and_weight_recovery_are_distinct():
    y = fixture()
    y[p.arm("restore", 1, "all", "all")][:4, 0] = -1
    y[p.arm("restore", 1, "all", "no_late")][3:6, 0] = -1
    t = r.measure(y, True)[0]["events"]["restore"]
    assert (t["swap"]["lost"], t["recovered"], t["newLoss"]) == (4, 3, 2)


def test_operator_and_restore_guards():
    row = {
        "checked": 112,
        "geometry": {},
        "restored": "a" * 64,
        "perturb": {k: [0.0] * 64 for k in p.STATES},
        **{s: {n: [1] for n in p.NAMES} for s in p.READS},
    }
    base = {"restored": row["restored"], **{s: row[s].copy() for s in p.READS}}
    verify.reference(row, base)
    row["perturb"]["restore"][1] = 0.01
    with pytest.raises(ValueError, match="activation dose"):
        verify.reference(row, base)
    row["perturb"]["restore"][1] = 0.0
    row["fixed"][p.NAMES[15]] = [2]
    with pytest.raises(ValueError, match="restored corners"):
        verify.reference(row, base)


@pytest.mark.skipif(
    not (p.ROOT / "pivot-alphabet.json").exists(), reason="private scores"
)
def test_all_signed_effects_by_item_on_real_sources():
    doc = json.loads((p.ROOT / "pivot-alphabet.json").read_bytes())
    jobs, meta = verify.load()
    # Only the geometry report rounds floats to 11 significant digits.
    # All source digests and restored score vectors still compare exactly.
    assert doc["alphabet"] == r.core.old.stable(meta.pop("alphabet"))
    for key, value in meta.items():
        assert doc[key] == value, key
    count = 0
    paired = {}
    for n, row in enumerate(doc["rows"]):
        i, z = divmod(n, 2)
        assert (i, z) == (row["row"], row["placement"])
        for stage in p.READS:
            observed = row[stage]

            def read(name, i=i, z=z, stage=stage):
                return (
                    np.stack([s[i][stage][name] for s in jobs])[:, z::2, :]
                    .swapaxes(0, 1)
                    .reshape(96, 8)
                )

            values = {}
            native = read("native")
            for e in p.STATES:
                y = {a: read(p.arm(e, *a)) for a in p.CORNERS}
                gaps = {a: x[:, 0] - x[:, 1] for a, x in y.items()}

                def action(v, gaps=gaps):
                    diff = [
                        gaps[0, k, v]
                        - gaps[0, k, "none"]
                        - gaps[1, k, v]
                        + gaps[1, k, "none"]
                        for k in ("all", "none")
                    ]
                    return diff[0] - diff[1]

                x = y[0, "none", "none"]
                margin = x[:, 0] - np.where(x[:, 4] == x[:, 0], x[:, 5], x[:, 4])
                values[e] = np.stack(
                    [
                        action("late"),
                        action("all") - action("no_late"),
                        action("all"),
                        x[:, 0] - x[:, 1],
                        margin,
                    ]
                )

                def win(d):
                    return (d[:, 0] == d[:, 4]) & (d[:, 4] > d[:, 5])

                before, after, undo = (
                    win(x),
                    win(y[1, "all", "all"]),
                    win(y[1, "all", "no_late"]),
                )
                a = observed["events"][e]
                assert (
                    a["native"]["wins"],
                    a["native"]["lost"],
                    a["native"]["gained"],
                ) == (
                    before.sum(),
                    (win(native) & ~before).sum(),
                    (~win(native) & before).sum(),
                )
                assert (a["swap"]["lost"], a["recovered"], a["newLoss"]) == (
                    (before & ~after).sum(),
                    (before & ~after & undo).sum(),
                    (before & after & ~undo).sum(),
                )
            for j, name in enumerate(p.EFFECTS):
                observed_test = observed["judgments"][name]
                x, y, t = [values[e][j] for e in ("restore", "cut", "only")]
                comparisons = [
                    x,
                    x - y,
                    x / 2 - y,
                    t,
                    t - x / 2,
                    *[values[e][j] - y for e in p.CONTROLS],
                ]
                ok = True
                for k, vector in zip(p.TESTS, comparisons, strict=True):
                    pair = observed_test["tests"][k]
                    for side, direction in (("positive", 1), ("negative", -1)):
                        obs = direction * vector
                        pos = int((obs > 0).sum())
                        neg = int((obs < 0).sum())
                        tail = sum(comb(pos + neg, k) for k in range(neg + 1)) / 2 ** (
                            pos + neg
                        )
                        accepted = bool(
                            row["eligible"]
                            and tail < 0.025 / 524288
                            and obs.mean() > 0
                            and np.sign(obs).reshape(4, 24).sum(1).min() > 0
                        )
                        assert pair[side]["passed"] == accepted
                        assert pair[side]["p"] == pytest.approx(tail, rel=1e-9, abs=0)
                        count += 1
                        if direction == 1:
                            ok &= accepted
                    paired.setdefault(
                        (row["context"], stage, name + ".contrast." + k), []
                    ).append(vector)
                assert ok == observed_test["confirmed"]
    assert count == doc["tails"] == 8640
    rng = np.random.default_rng(778670)
    weights = np.hstack(
        [rng.multinomial(96, [1 / 96] * 96, size=10000) for _ in range(2)]
    )
    for (c, stage, k), rows in paired.items():
        values = np.stack(rows).reshape(2, 8, 96).mean(1).flatten()
        lo, mean, hi = doc["summary"][c][stage]["ci"][k]
        assert np.isclose(mean, values.mean(), rtol=1e-9, atol=1e-9)
        assert np.allclose(
            np.quantile((weights @ values) / 192, [0.025, 0.975]),
            [lo, hi],
            atol=1e-9,
            rtol=1e-9,
        )
