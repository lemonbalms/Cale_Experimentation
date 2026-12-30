"""Independent scalar replay of archive scores, list pairing and exact sign tails."""

import json

import numpy as np
import pytest
from test_cale_pivot_strand_audit import audit_sign

from experiments.cale import pivot_parallax as p

DIGESTS = [
    "846045a7410c7d27b6bcf2e72b90386932924c4c390d0e10b991273eae62201b",
    "3560d02147e359392d4cdbeeed78bd63bf253e3fc6129720b5b8ed578cfc99be",
    "c3f2ae4a38424c3c9811123d107e2f4f7b24fd22189c07a055b47914950bcc67",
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


def recompute(sample, ch, method, key):
    rows = []
    for v in sample:
        base = v["reader"]["clean"]
        r = v["idx"]
        shift = [m - n for m, n in zip(base[key][r], base["original"][r], strict=True)]
        result = []
        for state in ("clean", "clamped"):
            x = v["reader"][state]
            logits = []
            for k in (0, 1):
                before = x["original"][r][k]
                delta = x[key][r][k] - before
                logits.append(
                    before
                    + {"anchor": delta - shift[k], "bias": shift[k], "raw": delta}[
                        method
                    ]
                )
            if ch == "D":
                logits.reverse()
            a, b = logits
            other = x["other"][1][r]
            result.extend(
                [
                    a - b,
                    int(a > max(b, other)),
                    int(v["clean"] and b > max(a, other)),
                    int(other > max(a, b)),
                    int(max(a, b) == other or a == b >= other),
                ]
            )
        rows.append(result)
    return np.array(rows).T


def test_all_strict_transitions_and_4448_paired_tests():
    report = json.loads((p.ROOT / "pivot-parallax.json").read_text())
    raw = [
        json.loads((p.ROOT / f"pivot-421/parallax-{j}.json").read_text())
        for j in range(3)
    ]
    assert [x["tokens"] for x in raw] == report["tokens"] == DIGESTS
    checked = 0

    def test(rec, key, a, b=0):
        nonlocal checked
        audit_sign(rec["tests"][key], a > b, a < b, p.FAMILY)
        checked += 1

    for i in range(24):
        panel = i // 8
        tag = ".".join((p.PANELS[panel], *p.FRAMES[i % 8]))
        asking = panel == 2 or (panel == 0) == bool(i % 2)
        frame = report["frames"][tag]
        assert asking == frame["asked"]
        contrasts = {}
        for ch in "BD":
            obs = sample(raw, i, ch)

            def rates(data, key, k):
                return np.array([s[key][k] for s in data])

            for key, arm in frame["scores"].items():
                for k, label in enumerate(("C", "T")):
                    assert rates(obs, key, k).sum() == arm[ch][label]
            if not asking:
                for mode in ("erase", "invert"):
                    rec = report["unasked"][tag][mode + "." + ch]
                    loss = [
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
                        for s in ("", "_plus", "_minus")
                    ]
                    assert [int(x.sum()) for x in loss] == rec["lost"]
                    test(rec, "overZero", loss[0])
                    test(rec, "plus", loss[0], loss[1])
                    test(rec, "minus", loss[0], loss[2])
                continue
            ref = report["cells"][tag + "." + ch]
            opposite = sample(raw, i ^ 1, ch)

            def t(k, obs=obs):
                return rates(obs, k, 1)

            def c(k, obs=obs):
                return rates(obs, k, 0)

            for arm in (
                ["15", "core", "core.7", "instruction", "signal"]
                if panel == 2
                else ["15", "core", "core.7"]
            ):
                test(ref, arm + ".overNative", t(arm))
                test(ref, arm + ".loss", c(p.NATIVE), c(arm))
                for direction in ("plus", "minus"):
                    ctrl = (
                        "core." + direction + ".7"
                        if arm == "core.7"
                        else arm + "." + direction
                    )
                    test(ref, arm + "." + direction, t(arm), t(ctrl))
                if panel != 2:
                    test(ref, arm + ".cue", t(arm), rates(opposite, arm, 1))
            for a, d, back in (
                ("15", "rest", "back"),
                ("instruction", "remainder", "return"),
            ):
                if a == "instruction" and panel != 2:
                    continue
                test(ref, d + ".drop", t(a), t(d))
                test(ref, d + ".correct", c(d), c(a))
                for side in ("plus", "minus"):
                    test(ref, d + "." + side, t(back + "." + side), t(d))

            def axis(x):
                return np.array([v["coefficient"] for v in x])

            test(
                ref, "coefficient", axis(sample(raw, i, "B")), axis(sample(raw, i, "D"))
            )
            if panel == 2:
                ctrl = sample(raw, i ^ 1, "D" if ch == "B" else "B")
                assert all(u["idx"] == v["idx"] for u, v in zip(obs, ctrl, strict=True))
                test(
                    ref, "cue.sign", (axis(obs) - axis(ctrl)) * (1 if ch == "B" else -1)
                )
                test(ref, "cue.more", t("signal"), t("core"))
                test(ref, "peer.more", t("core"), t("signal"))
            baseline = recompute(obs, ch, "raw", "original")
            common = t("core") * t("core.7")
            asym = report["asymmetry"][tag]
            col = int(ch == "D")
            assert common.sum() == asym["common"][col]
            for mode in ("erase", "invert"):
                stored = {}
                for method in ("raw", "bias", "anchor"):
                    rec = ref["reader"][mode][method]
                    variants = []
                    for idx, suffix in enumerate(("", "_plus", "_minus")):
                        y = recompute(obs, ch, method, mode + suffix)
                        for state, base in (("clean", 0), ("clamped", 5)):
                            arm = rec["arms"][idx][state]
                            assert arm["gap"] == pytest.approx(y[base].mean())
                            for n, key in enumerate(("C", "T", "other", "ties"), 1):
                                assert arm[key] == y[base + n].sum()
                        if idx == 0 and mode == "erase":
                            keep = c(p.NATIVE) * y[1]
                            back = common * y[6]
                            for k, z in (
                                ("kept", keep),
                                ("back", back),
                                ("stable", keep * back),
                            ):
                                assert asym["counts"][method][k][col] == z.sum()
                                contrasts.setdefault((method, k), []).append(z)
                        q = baseline - y
                        variants.append(
                            {
                                "loss": q[1],
                                "suppression": q[7],
                                "recovery": -q[6],
                                "margin": q[0],
                                "attenuation": q[0] - q[5],
                            }
                        )
                    stored[method] = variants[0]
                    for k, val in variants[0].items():
                        assert rec["means"][k] == pytest.approx(
                            [v[k].mean() for v in variants]
                        )
                        test(
                            rec, k + ".level", val, int(k in ("margin", "attenuation"))
                        )
                        test(rec, k + ".plus", val, variants[1][k])
                        test(rec, k + ".minus", val, variants[2][k])
                        if method != "raw" and k in ("suppression", "recovery"):
                            test(rec, k + ".overRaw", val, stored["raw"][k])
        if asking:
            rec = report["asymmetry"][tag]
            for (method, key), (left, right) in contrasts.items():
                test(rec, method + "." + key + ".B", left, right)
                test(rec, method + "." + key + ".D", right, left)
                if method == "raw":
                    x, y = contrasts["anchor", key]
                    test(rec, "reduction." + key, left - right, x - y)
                    test(rec, "increase." + key, x - y, left - right)
    assert checked == report["count"] == 4448
