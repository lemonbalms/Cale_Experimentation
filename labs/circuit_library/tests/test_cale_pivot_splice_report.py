"""Validate each item and the paired control extrema independently."""

import numpy as np
import pytest

from experiments.cale import pivot_splice_report as f
from tests.test_cale_pivot_state_report import rebuild


def test_invalid_control_dose_blocks_specific_effect_only():
    geom = np.zeros((96, 6, 2, 4))
    geom[..., :3] = 1
    assert f.controls(geom)["pass"]
    geom[44, 4, 1, 3] = 0.03
    assert f.controls(geom)["failed"] == [44]
    geom[3, 2, 0, 2] = float("inf")
    with pytest.raises(ValueError, match="control geometry"):
        f.controls(geom)
    x = {
        l: {
            tag: {
                k: np.zeros((96, 2)) for k in ("native", "gap", "other", "target_gap")
            }
            for tag in f.p.ARMS
        }
        for l in "AB"
    }
    gates = {l: {"pass": True} for l in x}
    details = {
        l: [
            {
                "pass": True,
                "source": True,
                **{
                    k: {b: {"pass": True} for b in f.p.BACKGROUNDS}
                    for k in ("cut", "rescue")
                },
            }
            for t in range(2)
        ]
        for l in x
    }
    tests = {k: {"pass": True} for k in f.terms(x)}
    assert all(f.verdict(gates, tests, details).values())
    details["B"][0]["cut"]["pair"]["pass"] = False
    tests["A.clean.rescue.specific.1.wins"]["pass"] = False
    d = f.verdict(gates, tests, details)
    assert d["B.pair.cut.raw.0"] and not d["B.difference.cut.0"] and not d["B.signal.0"]
    assert d["B.signal.rescue.0"] and not d["A.clean.1"] and d["A.clean.cut.1"]


def rows(study, report):
    result = f.preflight.read(study.ROOT / f"pivot-{study.key}.json")
    assert result == report.main()
    shards = [
        f.preflight.read(study.ROOT / f"pivot-{study.GROUPS[0]}/{study.key}-{j}.json")
        for j in range(3)
    ]
    for g, label in enumerate(study.GROUPS):
        block = result["cohorts"][label]
        for prompt, l in enumerate("AB"):
            for t in range(2):
                gap, records = rebuild(study, shards, g, prompt, t)
                for arm, tag in enumerate(study.ARMS):
                    scores = block["scores"][l][tag]
                    for b, (win, diff) in enumerate(
                        (("native", "gap"), ("other", "target_gap"))
                    ):
                        assert (gap[b, arm] > 0).sum() == scores[win][t]
                        assert abs(gap[b, arm].mean() - scores[diff][t]) < 1e-8
                for m, c in (("wins", (gap > 0).astype(int)), ("margin", gap)):

                    def compare(name, delta, l=l, t=t, m=m, block=block):
                        d = block["tests"][f"{l}.{name}.{t}.{m}"]
                        assert abs(d["mean"] - delta.mean()) < 1e-8
                        np.testing.assert_allclose(
                            d["panels"], delta.reshape(4, 24).mean(1), atol=1e-8
                        )

                    yield c, compare, records, block["audit"][l][t], t


def test_frozen_splice_recount():
    study = f.p.Study()
    for c, compare, records, audit, t in rows(study, f):
        idx = [0, 8, 9] + [j for j in range(32) if j not in f.p.REF]
        v = c[:, idx].reshape(2, 9, 3, 96)
        clean, first, pair = v[0, :, 0], v[1, :, 1], v[1, :, 2]
        for tag, y in zip(
            ("clean", "first", "pair", "difference"),
            (clean, first, pair, pair - first),
            strict=True,
        ):
            base, removed, cut, add, earlier, turn, plus, alt, repair = y
            np.testing.assert_array_equal(base, repair)
            compare(tag + ".global", base - removed)
            compare(tag + ".cut", base - cut)
            compare(tag + ".rescue", add - removed)
            compare(tag + ".cut.specific", np.minimum(earlier - cut, turn - cut))
            compare(tag + ".rescue.specific", np.minimum(add - plus, add - alt))
        raw = np.array([[z[2] for z in r["reads"]] for r in records])
        for j, tag in enumerate(("cut", "rescue")):
            for b, name in enumerate(f.p.BACKGROUNDS):
                assert audit[tag][name] == f.controls(raw[:, :, j, :, b, t, :])
