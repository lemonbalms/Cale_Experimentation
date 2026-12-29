"""Recount both targets, exact repairs, per-item controls and state prediction errors."""

import numpy as np
import pytest

from experiments.cale import pivot_norm_report as n
from experiments.cale import pivot_state_report as s
from experiments.cale import preflight


def test_missing_complement_prevents_an_inner_path_claim():
    gates = {l: {"pass": True} for l in "AB"}
    checks = {l: [{"pass": True} for t in (0, 1)] for l in "AB"}
    x = {
        l: {
            a: {k: np.zeros((96, 2)) for k in ("other", "target_gap")} for a in s.p.ARMS
        }
        for l in "AB"
    }
    tests = {k: {"pass": True} for k in s.terms(x)}
    assert len(tests) == 304 and all(s.verdict(gates, tests, checks).values())
    tests["A.at4.three.residual.1.margin"]["pass"] = False
    d = s.verdict(gates, tests, checks)
    assert not d["A.both.three.1"] and not d["A.at4.three.dominant.1"]
    assert d["A.at3.three.1"] and d["A.both.two.1"] and d["A.both.inner.1"]


def test_dose_loss_and_prediction_require_separate_evidence():
    gates = {l: {"pass": True} for l in "AB"}

    def audit():
        return {
            "source": True,
            **{
                k + "." + d: {"pass": True, "prediction": {"pass": True}}
                for k in n.p.BASE
                for d in n.p.DEST
            },
        }

    checks = {l: [audit(), audit()] for l in "AB"}
    x = {
        l: {
            a: {k: np.zeros((96, 2)) for k in ("other", "target_gap", "native", "gap")}
            for a in n.p.ARMS
        }
        for l in "AB"
    }
    tests = {k: {"pass": True} for k in n.terms(x)}
    assert len(tests) == 224 and all(n.verdict(gates, tests, checks).values())
    tests["B.switch.three.specific.0.wins"]["pass"] = False
    checks["A"][0]["native.two"]["pass"] = False
    checks["A"][1]["induced.both"]["prediction"]["pass"] = False
    result = n.verdict(gates, tests, checks)
    assert not result["B.native.three.0"] and result["B.loss.three.0"]
    assert not result["A.loss.two.0"] and result["A.gain.two.0"]
    assert not result["A.predict.all.1"] and result["A.native.both.1"]
    assert not n.prediction(np.zeros((96, 6, 3)))["pass"]
    assert not n.prediction(np.array([[[10, 0.05, 0.04]]]))["pass"]


def test_frozen_state_recount():
    verify(s)


def test_frozen_norm_recount():
    verify(n)


def rebuild(study, shards, g, prompt, t):
    gap = np.zeros((2, 32, 96))
    records = []
    for j, word in enumerate(study.panels()[g]):
        shard = shards[j % 3]
        row = g * 64 + prompt * 32 + j // 3
        assert word == shard["words"][row]
        item = shard["scores"][row]
        records.append(shard["audit"][row])
        for a, b in study.REPLAYS:
            for scores in item.values():
                assert scores[study.I[a] * 2 + t] == scores[study.I[b] * 2 + t]
        for arm in range(32):
            ix = 2 * arm + t
            y = item["top"][ix][0]
            hi, lo = item["values"][ix]
            for metric, pos in enumerate((3 * t, 3 * (1 - t))):
                letter = ord(word[pos]) - 33
                gap[metric, arm, j] = item["letters"][ix][letter - 32] - (
                    lo if letter == y else hi
                )
                assert (gap[metric, arm, j] > 0) == (letter == y and hi > lo)
    return gap, records


def verify(report):
    study = report.p.Study()
    result = preflight.read(study.ROOT / f"pivot-{study.key}.json")
    assert report.main() == result
    shards = [
        preflight.read(study.ROOT / f"pivot-{study.GROUPS[0]}/{study.key}-{i}.json")
        for i in range(3)
    ]
    for g, group in enumerate(study.GROUPS):
        block = result["cohorts"][group]
        for prompt, l in enumerate("AB"):
            for t in [0, 1]:
                gap, records = rebuild(study, shards, g, prompt, t)
                for arm, tag in enumerate(study.ARMS):
                    row = block["scores"][l][tag]
                    for b, (target, metric) in enumerate(
                        (("native", "gap"), ("other", "target_gap"))
                    ):
                        assert (gap[b, arm] > 0).sum() == row[target][t]
                        assert abs(gap[b, arm].mean() - row[metric][t]) < 1e-8
                if report == n:
                    errors = np.array([[v[3] for v in r["reads"]] for r in records])
                    for a, k in enumerate(("induced", "native")):
                        for j, site in enumerate(("three", "two", "both")):
                            y = errors[:, :, a * 3 + j, t]
                            truth = np.sqrt(
                                y[:, :, 1:].mean((0, 1)) / y[:, :, 0].mean()
                            )
                            measured = block["audit"][l][t][k + "." + site][
                                "prediction"
                            ]
                            np.testing.assert_allclose(
                                truth, [measured["relative"], measured["naive"]]
                            )
                for m, data in (("wins", (gap > 0).astype(int)), ("margin", gap)):

                    def cmp(key, values, m=m, l=l, t=t, block=block):
                        entry = block["tests"][f"{l}.{key}.{t}.{m}"]
                        assert abs(entry["mean"] - values.mean()) < 1e-8
                        np.testing.assert_allclose(
                            entry["panels"], values.reshape(4, 24).mean(1), atol=1e-8
                        )

                    if report == s:
                        for source in ("at3", "at4"):
                            cells = np.stack(
                                [data[1, 8]]
                                + [
                                    data[1, study.I[f"{source}.{j:03b}"]]
                                    for j in range(1, 8)
                                ]
                            )
                            cmp(source + ".inner.add", cells[6] - cells[0])
                            cmp(source + ".inner.drop", cells[7] - cells[1])
                            for name, b in (("three", 4), ("two", 2), ("rest", 1)):
                                cmp(f"{source}.{name}.add", cells[b] - cells[0])
                                cmp(f"{source}.{name}.drop", cells[7] - cells[b ^ 7])
                                if b != 1:
                                    cmp(
                                        f"{source}.{name}.residual",
                                        cells[b + 1] - cells[1],
                                    )
                                    cmp(
                                        f"{source}.{name}.pair", cells[6] - cells[b ^ 6]
                                    )
                    else:
                        for label, k, b, sign in (
                            ("gain", "induced", 1, 1),
                            ("loss", "native", 0, -1),
                            ("switch", "native", 1, 1),
                        ):
                            for dest in ("three", "two", "both"):
                                a, move, rot = [
                                    data[b, study.I[f"{k}.{dest}.{e}"]] * sign
                                    for e in ("actual", "moved", "rotate")
                                ]
                                cmp(
                                    label + "." + dest + ".specific",
                                    np.minimum(a - move, a - rot),
                                )
                                if dest != "both":
                                    other = "two" if dest == "three" else "three"
                                    cmp(
                                        label + "." + dest + ".drop",
                                        sign
                                        * (
                                            data[b, study.I[k + ".both.actual"]]
                                            - data[
                                                b, study.I[k + "." + other + ".actual"]
                                            ]
                                        ),
                                    )


def test_incomplete_read_coverage_fails():
    with pytest.raises(ValueError, match="layer coverage"):
        n.audit([{"reads": []}] * 96)
