"""Synthetic score oracle and independent reference counts on the recorded controls."""

import json
from collections import Counter
from copy import deepcopy

import numpy as np
import pytest

from experiments.cale import pivot_quill_report as r


def test_role_cue_changes_requested_answer_without_relabeling_last_signal():
    q = r.p.panels()[0]
    scores = np.zeros((96, len(r.ARMS), 4, 26))
    for i, row in enumerate(q):
        for j, w in enumerate(row):
            c = ord(w[-1]) - 65
            scores[i, :, j, c] = 7
            scores[i, :, j, ord(w[0]) - 65] = 5
            scores[i, r.I["matrix"], j, c] = 4
            scores[i, r.I["swap"], j, ord(row[(j + 1) % 4][-1]) - 65] = 8
            scores[i, r.I["zero"], j, c] = 5
    ids = np.argsort(-scores, axis=-1)[..., :2]
    values = np.take_along_axis(scores, ids, axis=-1)
    x = {
        "letters": scores,
        "values": values,
        "top": ids + 32,
        "move": np.zeros((96, 47, 4)),
    }
    last = r.endpoints(q, x, "last")
    first = r.endpoints(q, x, "first")
    for s in [first, last]:
        assert s["outcomes"]["matrix"]["drop"] == 3
        assert s["outcomes"]["swap"]["donor"] == 384
        assert s["outcomes"]["swap"]["shift"] == 8
        assert s["outcomes"]["zero"]["ties"] == 384
    assert last["outcomes"]["matrix"]["lost"] == 384
    assert first["outcomes"]["matrix"]["gained"] == 384
    assert first["outcomes"]["matrix"]["loss"] == -3
    assert last["outcomes"]["matrix"]["loss"] == 3
    assert last["outcomes"]["zero"]["correct"] == 0
    assert np.array_equal(last["drop"], first["drop"])


def test_frobenius_and_first_cue_gates_do_not_override_other_tests(monkeypatch):
    def scores():
        return {
            "eligibility": {"A": {"pass": True}},
            **{k: np.zeros((96, len(r.ARMS))) for k in ("drop", "loss", "shift")},
        }

    last, first = scores(), scores()
    for arm in ["matrix", "columns", "swap", "union", "zero", "rank0"]:
        for field in ["drop", "loss", "shift"]:
            last[field][:, r.I[arm]] = 1

    def constant(terms, *, family):
        assert family == 512 and len(terms) == 54
        assert all((v == v[0]).all() for v, _ in terms.values())
        return {k: {"pass": bool(v[0] > 0)} for k, (v, _) in terms.items()}

    monkeypatch.setattr(r.trio_stats, "evaluate", constant)
    errors = {"matrix": 0.03, "columns": 0, "single": [0] * 16}
    v = r.tests_for(last, first, errors)["verdict"]
    assert all(
        v[k]
        for k in [
            "matrix",
            "matrix_role",
            "columns",
            "columns_role",
            "union",
            "only",
            "swap",
            "rank0",
        ]
    )
    assert not v["rank1"]
    errors.update(matrix=0.03001)
    errors["single"][0] = 0.0301
    first["eligibility"]["A"]["pass"] = False
    v = r.tests_for(last, first, errors)["verdict"]
    assert v["columns"] and not v["columns_role"] and not v["matrix"] and not v["rank0"]
    errors["columns"] = 0.031
    v = r.tests_for(last, first, errors)["verdict"]
    assert not v["columns"] and not v["swap"] and v["only"]


def test_job_order_and_integer_group_offsets_preserve_stem_order():
    records = {}
    for j in range(3):
        for b, entry in enumerate(r.p.layout(j)):
            if b < 6:
                continue
            n = [
                r.p.panels()[entry["group"]].index(
                    entry["words"][i // 4 * 4 : i // 4 * 4 + 4]
                )
                for i in range(64)
            ]
            records[j, b] = {
                "scores": dict.fromkeys(
                    r.ARMS, dict.fromkeys(["top", "letters", "values"], n)
                ),
                "movement": dict.fromkeys(r.ARMS + ["matrix_vs_output"], n),
            }
    for group in range(4):
        for frame in r.p.FRAMES:
            a = r.group_rows(records, group, frame)
            assert np.array_equal(a["top"][:, 0, 0, 0], np.arange(96))
            assert np.array_equal(a["move"][:, -1, -1], np.arange(96))


def test_reject_altered_training_mask_dose_and_restore():
    saved = json.loads((r.p.ROOT / "pivot-quill.json").read_text())

    def inspect(banks):
        return r.verify_banks(banks, saved["norms"], saved["weight"])

    assert inspect(saved["banks"]) == saved["errors"]
    bad = deepcopy(saved["banks"])
    bad[0]["ids"].reverse()
    with pytest.raises(ValueError, match="training ranks"):
        inspect(bad)
    bad = deepcopy(saved["banks"])
    bad[1]["frobenius"]["rank2"] += 1
    with pytest.raises(ValueError, match="matrix norm"):
        inspect(bad)
    rec = json.loads((r.p.ROOT / "pivot-381/quill_edit-1.json").read_text())["records"][
        0
    ]
    native = rec["scores"]["clean"]
    r.verify_record(rec, native)
    rec["movement"]["restore"][0] = 1
    with pytest.raises(ValueError, match="restored displacement"):
        r.verify_record(rec, native)
    rec["scores"]["restore"]["letters"][0][0] += 1
    with pytest.raises(ValueError, match="native restoration"):
        r.verify_record(rec, native)


def test_recompute_strict_winners_effects_and_single_column_evidence():
    result = json.loads((r.p.ROOT / "pivot-quill.json").read_text())
    assert r.main() == result
    counts = Counter()
    for job in range(3):
        data = json.loads((r.p.ROOT / f"pivot-381/quill_edit-{job}.json").read_text())
        layout = r.p.layout(job)
        for row in data["records"]:
            b = layout[row["batch"]]
            group = r.GROUPS[b["group"]]
            family = group[:4]
            frame = b["frame"]
            for arm, d in row["scores"].items():
                for i, w in enumerate(b["words"]):
                    letter = w[0] if frame == "first" else w[-1]
                    a = ord(letter) - 65
                    scores = d["letters"][i]
                    winner = d["top"][i][0]
                    hi, second = d["values"][i]
                    gap = scores[a] - (second if winner == a + 32 else hi)
                    rivals = [scores[ord(c) - 65] for c in family if c != w[-1]]
                    last = scores[ord(w[-1]) - 65]
                    donor = ord(b["words"][i // 4 * 4 + (i + 1) % 4][-1]) - 65
                    counts[group, frame, arm, "correct"] += int(gap > 0)
                    counts[group, frame, arm, "lead"] += gap
                    counts[group, frame, arm, "relative"] += last - sum(rivals) / 3
                    counts[group, frame, arm, "donor"] += int(
                        winner == donor + 32 and hi > second
                    )
                    counts[group, frame, arm, "delta"] += scores[donor] - last
    for group, frames in result["groups"].items():
        for frame, g in frames.items():
            for arm, o in g["outcomes"].items():
                for field in ("correct", "donor"):
                    assert counts[group, frame, arm, field] == o[field]
                for field in ("lead", "relative"):
                    assert counts[group, frame, arm, field] / 384 == pytest.approx(
                        o[field], abs=1e-10
                    )
                assert (
                    counts[group, frame, arm, "delta"]
                    - counts[group, frame, "clean", "delta"]
                ) / 384 == pytest.approx(o["shift"])
    for n, family in enumerate(r.p.FAMILIES):
        expected = []
        for rank, idx in enumerate(result["banks"][n]["ids"]):
            if result["errors"][n]["single"][rank] > 0.03:
                continue
            ok = []
            for g, frames in result["groups"].items():
                if g[:4] != family:
                    continue
                for frame in r.p.FRAMES[:2]:
                    stat = frames[frame]
                    ok.append(all(a["pass"] for a in stat["eligibility"].values()))
                    for key in ("drop", "control"):
                        test = stat["tests"][f"rank{rank}.{key}.margin"]
                        ok.append(min(test["panels"] + test["lower"]) > 0)
            if all(ok):
                expected.append(idx)
        assert expected == result["single_columns"][family]
