import json
from copy import deepcopy

import numpy as np
import pytest

from experiments.cale import pivot_ferry_report as r

p = r.p


def test_stem_order_and_stage_specific_signs(monkeypatch):
    jobs = []
    for j in range(3):
        rows = []
        for block in p.layout(j):
            rec = {}
            for key in p.SCORES:
                values = {"letters": [], "top": [], "values": []}
                for word in block["words"]:
                    letter = ord(word[-1]) - 65
                    start = ord(word[0]) - 65
                    v = [0] * 26
                    v[letter] = (
                        1
                        if word.endswith("J") and key in ("pair", "pair.insert.gate")
                        else 4
                    )
                    v[start] = 2
                    ids = sorted(range(26), key=lambda i: -v[i])[:2]
                    values["letters"].append(v)
                    values["top"].append([x + 32 for x in ids])
                    values["values"].append([v[x] for x in ids])
                rec[key] = values
            rows.append(
                {
                    "scores": rec,
                    "movement": {k: [[1, 0, 0]] * 64 for k in r.BASE},
                    "dose": [[1, 1]] * 64,
                    "matches": {k: [[1, 0]] * 64 for k in r.REFS},
                }
            )
        jobs.append(rows)
    monkeypatch.setattr(
        r.trio_stats,
        "evaluate",
        lambda terms, family, strata: {
            k: {"pass": bool((v[0] > 0).all())} for k, v in terms.items()
        },
    )
    for i, panel in enumerate(p.PANELS):
        c = r.cell(jobs, i, "last")
        metrics, data, wins, _ = c
        for mode in ("insert", "repair", "total"):
            assert (r.effect(data["lead"], "pair", mode, "gate") == 3).all()
        for k in ("pair", "pair.insert.gate"):
            assert metrics["endings"]["J"]["outcomes"][k]["lost"] == 96
            assert metrics["endings"][panel[1]]["outcomes"][k]["lost"] == 0
        x = metrics["endings"]["J"]["outcomes"]["pair.repair.gate"]
        assert x["gained"] == 96
        assert r.signs(wins, "repair")["own"]["for"] == 96
        assert r.signs(wins, "repair")["usable"] == 0
        assert r.signs(wins, "total")["matched"]["for"] == 96
        test = r.analyze(c, r.cell(jobs, i, "first"))
        assert len(test["tests"]) == 44
        assert not test["verdict"]["path"]


def test_direction_cosine_or_source_mismatch_blocks_joint_claim():
    a = {"eligible": True, "controls": {f"pair.{m}": {"cosine": 0.20} for m in p.MODES}}
    base = {"endings": {"J": a}, "excess": 0}
    exact = {
        k: {"own": {"pass": True}, "matched": {"pass": True}}
        for k in ("total", *p.MODES)
    }
    passed = {
        k + ".margin": {"pass": True}
        for k in (
            "direction",
            "total",
            "insert_gate",
            "repair_gate",
            "cue_insert",
            "cue_total",
            "cue_repair",
        )
    }
    assert r.decide(base, base, passed, exact)["path"]
    modified = deepcopy(base)
    modified["endings"]["J"]["controls"]["pair.repair"]["cosine"] = -0.201
    assert not r.decide(modified, base, passed, exact)["path"]
    modified["endings"]["J"]["controls"]["pair.repair"]["cosine"] = None
    assert not r.decide(modified, base, passed, exact)["path"]
    assert not r.decide(dict(base, excess=1), base, passed, exact)["path"]
    assert not r.decide(base, dict(base, excess=1), passed, exact)["cue_total"]


def test_strict_threshold_uses_512_comparisons():
    wins = {k: np.ones((96, 2), bool) for k in ["clean", "pair", "other"]}
    for n in (14, 15):
        wins["pair"][:n, 0] = False
        result = r.signs(wins, "total")
        assert result["own"] == result["matched"]
        assert result["own"]["p"] == 2**-n
        assert result["own"]["pass"] == (n == 15)


def test_replay_all_raw_scores_and_reject_impossible_controls():
    saved = json.loads((p.ROOT / "pivot-ferry.json").read_text())
    assert r.main() == saved
    _, jobs, _ = r.load(p.ROOT)
    row = deepcopy(jobs[0][0])
    row["scores"]["undo"]["letters"][0][2] += 1
    with pytest.raises(ValueError, match="undo"):
        r.validate(row)
    row = deepcopy(jobs[0][0])
    row["matches"]["pair.insert"][0] = [1, 1.1]
    with pytest.raises(ValueError, match="distance"):
        r.validate(row)
    row = deepcopy(jobs[0][0])
    row["movement"]["pair"][0] = [0, 1, 1]
    with pytest.raises(ValueError, match="scalar"):
        r.validate(row)
