"""External checks of all directed pairs and independent exclusions."""

import json

import pytest

from experiments.cale import pivot_atlas_specificity as s

p = s.p


def test_two_eligible_recipients_only_and_no_shift_substitution():
    q = ["UVXZA", "UVXZC", "UVXZB", "UVXZD"]
    records = {}
    for shift, j in ((3, 1), (1, 3)):
        z = [[0] * 26 for _ in range(64)]
        for arm, v in zip(
            ("clean", "code", "code.control", "reverse"), (1, 5, 2, -1), strict=True
        ):
            z[4 * s.r.I[arm] + j][0] = v + j
            z[4 * s.r.I[arm] + j][1] = j
        records[71, shift] = {"item": 71, "shift": shift, "readout": {"letters": z}}
    assert s.effects([q], [71], records, "A", "B").tolist() == [[4, 3, 6, 2]]
    records[71, 3]["shift"] = 2
    with pytest.raises(ValueError, match="mismatched rotation"):
        s.effects([q], [71], records, "A", "B")


def test_all_raw_rival_contrasts_agree_and_preserve_failures():
    report = json.loads((p.ROOT / "pivot-atlas-specificity.json").read_text())
    assert len(report["pairs"]) == 24
    assert report["plan"] == s.lab_plan.digest(s.PLAN)
    for family in p.FAMILIES:
        for a in family:
            verdicts = []
            for b in family:
                if a == b:
                    continue
                decisions = []
                for c in report["cohorts"].values():
                    checks = [
                        v for k, v in c["tests"].items() if k.startswith(a + b + ".")
                    ]
                    assert len(checks) == 4
                    decisions.append(
                        c["qualified"][family]
                        and all(min(t["panels"] + t["lower"]) > 0 for t in checks)
                    )
                verdicts.append(all(decisions))
                assert report["pairs"][a + b] == all(decisions)
            assert report["letters"][a] == all(verdicts)
    # Summing over competitors for each source recovers the original donor contrast on average.
    primary = json.loads((p.ROOT / "pivot-atlas.json").read_text())
    assert primary["hashes"] == report["hashes"]
    for label, group in report["cohorts"].items():
        for family in p.FAMILIES:
            values = [
                v["mean"]
                for k, v in group["tests"].items()
                if k.endswith(".raw.margin") and k[0] in family
            ]
            assert len(values) == 12
            assert sum(values) / 12 == pytest.approx(
                primary["cohorts"][label][family]["mean"]["code"], abs=1e-8
            )
