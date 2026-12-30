"""Recount the held-out letter effects from raw vocabulary scores and actual donor roles."""

import json
from collections import Counter, defaultdict
from copy import deepcopy

import pytest

from experiments.cale import pivot_atlas_report as r

p = r.p


def load(name):
    return json.loads((p.ROOT / name).read_text())


def test_no_decision_or_count_changes_during_replay():
    report = load("pivot-atlas.json")
    assert json.loads(json.dumps(r.main(), allow_nan=False)) == report
    for claim, decision in report["replicated"].items():
        expected = True
        for cohort in report["cohorts"].values():
            for group in cohort.values():
                assert len(group["cases"]) == 384
                gates = [v["pass"] for v in group["native"].values()]
                gates.append(group["max_injection_error"] <= 0.03)
                gates.append(group["max_local_error"] <= 0.03)
                checks = list(r.BANK[claim])
                if claim == "alignment":
                    checks.extend(r.BANK["transfer"])
                for k in checks:
                    result = group["tests"][k + ".margin"]
                    gates.append(min(result["panels"] + result["lower"]) > 0)
                expected &= all(gates)
        assert decision == expected


def test_all_letters_and_winners_agree_with_recorded_scores():
    report = load("pivot-atlas.json")
    seen = set()
    totals = Counter()
    changes = Counter()
    by_arm = defaultdict(set)
    for job in range(3):
        shard = load(f"pivot-376/atlas-{job}.json")
        assert shard["code"] == report["code"]
        for rec in shard["records"]:
            item = rec["item"]
            if item < 96:
                assert "readout" not in rec
                continue
            ci, offset = divmod(item - 96, 192)
            stem, g = divmod(offset, 2)
            label, ends = "AB"[ci], p.FAMILIES[g]
            words = p.panels()[1 + ci][offset]
            shift = rec["shift"]
            group = report["cohorts"][label][ends]
            assert (item, shift) not in seen
            seen.add((item, shift))
            values = rec["readout"]
            for j, w in enumerate(words):
                case = group["cases"][4 * stem + j]
                donor = words[(j + shift) % 4][-1]
                assert case["word"] == w and case["donors"][shift - 1] == donor
                other = sorted(set(ends) - {w[-1], donor})
                for k, arm in enumerate(p.ARMS):
                    n = k * 4 + j
                    first, second = values["values"][n]
                    idx = values["top"][n][0]
                    winner = idx if first > second else -1
                    letters = dict(
                        zip(
                            "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                            values["letters"][n],
                            strict=True,
                        )
                    )
                    gap = letters[w[-1]] - (second if idx == ord(w[-1]) - 33 else first)
                    score = letters[donor] - sum(letters[c] for c in other) / 2
                    if not k:
                        baseline = score
                        was = gap > 0
                    key = (label, ends, arm)
                    totals[key] += score - baseline
                    changes[key, "correct"] += gap > 0
                    changes[key, "ties"] += winner < 0
                    for name, active in (
                        ("lost", was and gap <= 0),
                        ("gained", not was and gap > 0),
                    ):
                        changes[key, name] += active
                        if active:
                            by_arm[key, name].add(w)
                    assert case["winner"][k][shift - 1] == winner
                    assert case["response"][k][shift - 1] == score - baseline
                    assert case["lead"][k][shift - 1] == gap
    assert len(seen) == 1152
    for key, value in totals.items():
        label, ends, arm = key
        group = report["cohorts"][label][ends]
        assert group["mean"][arm] == pytest.approx(value / 1152, abs=1e-10)
        for name in ("correct", "ties", "gained", "lost"):
            assert group["outcome"][arm][name] == changes[key, name]
        for name in ("lost", "gained"):
            assert group["outcome"][arm][name + "_distinct"] == len(by_arm[key, name])


def test_rejects_modified_dose_baseline_and_code_geometry():
    raw = load("pivot-376/atlas-0.json")
    rec = raw["records"][288]
    code = raw["code"]
    base = {k: v[:4] for k, v in raw["natural"][6].items()}
    r.validate(rec, code, base)
    bad = deepcopy(rec)
    bad["stats"]["lengths"][0][0] *= 2
    with pytest.raises(ValueError, match="directions"):
        r.validate(bad, code, base)
    bad = deepcopy(code)
    bad["cos"][1][2][2] = 0
    with pytest.raises(ValueError, match="cosines"):
        r.valid_code(bad)
    base["letters"][0][0] += 1
    with pytest.raises(ValueError, match="grid baseline"):
        r.validate(rec, code, base)


def test_transfer_and_directional_loss_require_separate_evidence():
    y = dict.fromkeys(p.ARMS, 0.0)
    y.update(
        {
            "code": 1.0,
            "reverse": -0.5,
            "edit": 0.5,
            "remove": 0.5,
            "remove.control": 0.5,
        }
    )
    c = r.contrasts(y)
    assert all(c[k] > 0 for k in r.BANK["transfer"])
    assert not any(c[k] > 0 for k in r.BANK["alignment"])
    y["code.control"] = 2
    assert r.contrasts(y)["code_control"] < 0


def test_calibration_deduplicates_n_and_checks_repetitions():
    fit = p.panels()[0]
    data = {
        i: {"values": [[3, 1] for _ in q], "top": [[ord(w[-1]) - 33, 90] for w in q]}
        for i, q in enumerate(fit)
    }
    data[0]["values"][1] = [3, 3]
    assert r.calibration_report(fit, data) == {
        "N": {"n": 32, "correct": 32, "ties": 0},
        "other": {"n": 288, "correct": 287, "ties": 1},
    }
    data[1]["top"][0][0] = 36
    with pytest.raises(ValueError, match="calibration baseline"):
        r.calibration_report(fit, data)
