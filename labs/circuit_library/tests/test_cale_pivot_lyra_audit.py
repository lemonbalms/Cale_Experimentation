"""Independent scalar replay of archive scores, list pairing and exact sign tails."""

import json

import numpy as np
import pytest
from test_cale_pivot_strand_audit import audit_sign

from experiments.cale import pivot_lyra as p

DIGESTS = [
    "53240d9042924cea092279dc406fac5b60cb030474118ba5d05dd9a8d45709ed",
    "c95143fd1a66fa8715f82c1dcb4f308bb3b76974241018ca97cf9b8559783504",
    "da91ba6f30ad74bfd44af08f30c4c9dd5eafdac1a6f76ab6737530fb01a42607",
]


def sample(raw, i, ch):
    first = i % 2 == 0
    group = i // 8
    out = []
    for n, pair in enumerate(p.pairs()[group * 96 : (group + 1) * 96]):
        index = 0 if group == 1 or (group == 2 and first) else -1
        branch = 0 if pair[0][index] == ch else 1
        row = raw[n % 3]["rows"][i]
        r = n // 3 * 2 + branch
        truth = ord(pair[branch][0 if first else -1]) - 33
        alt = 35 if ch == "B" else 33
        scores = {k: v for k, v in row["scores"].items()}
        scores.update(row["held"])

        def wins(v, r=r):
            u, v2 = v["values"][r]
            return v["top"][r][0] if u > v2 else -1

        orig = wins(scores[p.NATIVE]) == truth
        v = {
            "step": row["step"][r],
            "matched_step": row["match"][r],
            "clean": orig,
            "coefficient": row["coefficient"][r],
            "idx": r,
            "reader": row["reader"],
            "truth": truth,
        }
        for key, x in scores.items():
            v[key] = (int(wins(x) == truth), int(orig and wins(x) == alt))
        v["y"] = scores[p.NATIVE]["letters"][r][truth - 32]
        out.append(v)
    return out


def inspect(obs, ch, key):
    out = []
    for v in obs:
        r = v["idx"]
        states = []
        for condition in ("clean", "held", "live"):
            row = v["reader"][condition]
            a, b = row[key][r]
            if ch == "D":
                a, b = b, a
            other = row["other"][1][r]
            states.extend(
                [
                    a - b,
                    int(a > max(b, other)),
                    int(v["clean"] and b > max(a, other)),
                    int(other > max(a, b)),
                    int(a == b >= other or max(a, b) == other),
                ]
            )
        out.append(states)
    return np.array(out).T


def column(x, label, k=1):
    return np.array([v[label][k] for v in x])


def test_every_comparison_replayed_from_raw_logit_records():
    result = json.loads((p.ROOT / "pivot-lyra.json").read_text())
    raw = [
        json.loads((p.ROOT / f"pivot-424/lyra-{j}.json").read_text()) for j in range(3)
    ]
    assert result["tokens"] == [x["tokens"] for x in raw] == DIGESTS
    checks = 0

    def check(record, label, x, y=0):
        nonlocal checks
        audit_sign(record["tests"][label], x > y, x < y, 16384)
        checks += 1

    def paired(record, label, x, y):
        check(record, label + ".more", x, y)
        check(record, label + ".less", y, x)

    all_obs = {(i, ch): sample(raw, i, ch) for i in range(24) for ch in "BD"}
    labels = ("last", "first", "cross")
    for (i, ch), obs in all_obs.items():
        match_idx = (i + 8 if i < 8 else i - 8 if i < 16 else i) ^ 1
        match = all_obs[match_idx, ch]
        opposite = all_obs[i ^ 1, ch]
        assert all(
            v["matched_step"] == np.sign(v["step"]) * abs(w["step"])
            for v, w in zip(obs, match, strict=True)
        )
        k = ".".join((labels[i // 8], *p.FRAMES[i % 8]))
        fr = result["frames"][k]
        for key, scores in fr["scores"].items():
            assert column(obs, key, 0).sum() == scores[ch]["C"]
            assert column(obs, key).sum() == scores[ch]["T"]
        tag = k + "." + ch
        if i < 16 and (i < 8) != bool(i % 2):
            for mode in p.TREATMENTS:
                rec = result["unasked"][tag][mode]
                losses = [
                    np.array(
                        [
                            int(
                                v["clean"]
                                and max(v["reader"]["clean"][mode + s][v["idx"]])
                                >= v["y"]
                            )
                            for v in obs
                        ]
                    )
                    for s in p.SUFFIXES
                ]
                assert [v.sum() for v in losses] == rec["loss"]
                for label, ctrl in zip(
                    ("level", "plus", "minus"), (0, *losses[1:]), strict=True
                ):
                    check(rec, label, losses[0], ctrl)
            continue
        cell = result["cells"][tag]
        for arm in ("15", "core", "core.7", "match", "match.7"):
            t = column(obs, arm)
            check(cell, arm + ".native", t)
            check(cell, arm + ".loss", column(obs, p.NATIVE, 0), column(obs, arm, 0))
            for side in ("plus", "minus"):
                target = (
                    arm.replace(".7", "")
                    + "."
                    + side
                    + (".7" if arm.endswith(".7") else "")
                )
                check(cell, arm + "." + side, t, column(obs, target))
            if i < 16:
                check(cell, arm + ".unasked", t, column(opposite, arm))
        check(cell, "rest.drop", column(obs, "15"), column(obs, "rest"))
        check(cell, "rest.wins", column(obs, "rest", 0), column(obs, "15", 0))
        for side in ("plus", "minus"):
            check(
                cell, "rest." + side, column(obs, "back." + side), column(obs, "rest")
            )
        if i % 2:
            rec = result["comparisons"][tag]
            paired(
                rec,
                "length",
                np.abs([v["step"] for v in obs]),
                np.abs([v["step"] for v in match]),
            )
            for path, post in (("live", ""), ("held", ".7")):
                a, b = column(obs, "core" + post), column(obs, "match" + post)
                c, d = column(match, "match" + post), column(match, "core" + post)
                assert [x.sum() for x in (a, b, c, d)] == rec["paths"][path]["counts"]
                for name, u, v in (
                    ("natural", a, d),
                    ("at_last", a, c),
                    ("at_first", b, d),
                    ("within_last", a, b),
                    ("within_first", c, d),
                ):
                    paired(rec, path + "." + name, u, v)

        native = inspect(obs, ch, "original")
        comparisons = {}
        for mode in p.TREATMENTS:
            rec = cell["reader"][mode]
            variants = []
            for j, suffix in enumerate(p.SUFFIXES):
                y = inspect(obs, ch, mode + suffix)
                for idx, state in enumerate(("clean", "held", "live")):
                    outcomes = rec["outcomes"][j][state]
                    assert outcomes["gap"] == pytest.approx(y[5 * idx].mean())
                    for h, field in enumerate(("C", "T", "other", "ties"), 1):
                        assert y[5 * idx + h].sum() == outcomes[field]
                gap = native - y
                effects = {"loss": gap[1]}
                keep = native[1] * y[1]
                stable = {"kept": keep}
                for path, z in (("held", 5), ("live", 10)):
                    effects[path + ".suppress"] = gap[z + 2]
                    effects[path + ".recover"] = -gap[z + 1]
                    effects[path + ".response"] = gap[0] - gap[z]
                    restored = native[z + 2] * y[z + 1]
                    stable[path] = keep * restored
                    if j == 0:
                        assert restored.sum() == rec["paths"][path]["restored"]
                        assert (
                            stable[path].sum()
                            == rec["paths"][path]["kept_and_restored"]
                        )
                variants.append(effects)
                if j == 0:
                    assert keep.sum() == rec["kept"]
                    assert (abs(gap[0]) <= 1).sum() == rec["stable"]
                    assert np.abs(gap[0]).mean() == pytest.approx(rec["mean_abs_drift"])
                    comparisons[mode] = stable
                    if not mode.startswith("original_axis"):
                        for name, value in stable.items():
                            paired(
                                rec,
                                name + ".vs_original",
                                value,
                                comparisons["original_axis." + mode[-1]][name],
                            )
            for name, val in variants[0].items():
                assert rec["means"][name] == pytest.approx(
                    [x[name].mean() for x in variants]
                )
                check(rec, name + ".level", val, 1 if name.endswith("response") else 0)
                for side, x in zip(("plus", "minus"), variants[1:], strict=True):
                    check(rec, name + "." + side, val, x[name])
    assert checks == result["count"] == 8112


def test_calibration_on_real_sums_matches_an_independent_qr_projection():
    raw = [
        json.loads((p.ROOT / f"pivot-423/agate-{j}.json").read_text()) for j in range(3)
    ]
    fit = json.loads((p.ROOT / "pivot-agate.json").read_text())
    old = json.loads((p.ROOT / "pivot-filament-calibration.json").read_text())
    original = np.array(old["vectors"]["BD"]).reshape(4, 2048)[[0, 2]]
    prediction = np.sum(
        original / np.linalg.norm(original, axis=1, keepdims=True), axis=0
    )
    assert np.allclose(
        prediction / np.linalg.norm(prediction),
        fit["vectors"]["original_axis"][0],
        rtol=0,
        atol=1e-12,
    )
    means = {
        key: np.sum([[s[key] for s in x["rows"]] for x in raw], axis=0) / 96
        for key in ("clean", "held", "live")
    }
    states = means["clean"].reshape(32, 2048)
    q = np.linalg.qr(states.T)[0]
    assert np.linalg.matrix_rank(states) == 32
    for axis, (v, r) in fit["vectors"].items():
        assert np.max(abs(states @ r)) < 1e-9
        assert np.linalg.norm(r) == pytest.approx(1)
        assert abs(np.dot(r, v)) < 1e-9
        if axis == "original_axis":
            continue
        assert np.max(abs(states @ v)) < 1e-9
        target = prediction
        if axis != "protected":
            z = (means["clean"] - means[axis])[:4]
            target = (z[:, 0] - z[:, 1]).mean(0) / 2
        residual = target - q @ (q.T @ target)
        length = np.linalg.norm(residual)
        np.testing.assert_allclose(residual / length, v, atol=1e-10, rtol=0)
        assert length / np.linalg.norm(target) == pytest.approx(
            fit["surviving_length"][axis]
        )
        if axis != "protected":
            assert fit["upper_bound"][axis] == pytest.approx(
                [2 * i * fit["radius"] * length for i in (1, 2)]
            )
