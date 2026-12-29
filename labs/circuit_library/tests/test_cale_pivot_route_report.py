"""Recount each decision and causal contrast independently of the study decoder."""

import numpy as np
import pytest

from experiments.cale import pivot_content, preflight
from experiments.cale import pivot_route_report as r

p = r.p


@pytest.mark.parametrize("key", p.GROUPS)
def test_each_cut_requires_real_damage_in_each_partition(key):
    spec = p.Study(key)
    raw = [
        {
            "early": list(range(25, 32)),
            "geometry": [[[1, 1, 0]] * 4] * 2,
            "reads": [[i, *[[1.0, 1.0] for _ in range(4)]] for i in range(32, 40)],
        }
        for _ in range(96)
    ]
    assert all(q["pass"] for q in r.audit(raw, spec))
    for row in raw[0]["reads"]:
        if spec.steps[row[0]] == 1:
            row[4][1] = 0
    a, b = r.audit(raw, spec)
    assert a["pass"] and not b["pass"]
    assert b["cuts"]["repair.1.-2"]["affected"] == [95, 96]
    raw[0]["reads"].reverse()
    with pytest.raises(ValueError, match="coverage"):
        r.audit(raw, spec)


def test_failed_repair_or_control_prevents_even_a_strong_local_claim():
    x = {
        l: {
            tag: {m: np.zeros((96, 2)) for m in p.timing.METRICS.values()}
            for tag in p.I
        }
        for l in "AB"
    }
    tests = {name: {"pass": True} for name in p.terms(x)}
    audit = {l: [{"pass": True}, {"pass": True}] for l in "AB"}
    gates = {l: {"pass": True} for l in "AB"}

    def verdict():
        return r.verdict(gates, tests, audit)

    assert all(verdict().values())
    tests["A.a.drop.10.1.margin"]["pass"] = False
    v = verdict()
    assert v["A.selective.1"] and v["A.b.1"] and not v["A.a.1"] and not v["A.a.10.1"]
    tests["A.prefer.1.1.wins"]["pass"] = False
    v = verdict()
    assert not v["A.selective.1"] and v["A.sender.1.1"] and not v["A.b.1"]
    assert v["A.selective.0.1"] and v["A.b.01.1"] and not v["A.b.11.1"]
    tests["B.specific.0.margin"]["pass"] = False
    audit["B"][1]["pass"] = False
    gates["A"]["pass"] = False
    assert not any(verdict().values())


def recount(shards, words, offset, t):
    gaps = np.zeros((32, 96))
    original = np.zeros((96, 2), bool)
    for n, w in enumerate(words):
        shard = shards[n % 3]
        idx = offset + n // 3
        rec = shard["scores"][idx]
        assert shard["words"][idx] == w
        for a, b in p.REPLAYS:
            for field in ("top", "values", "letters"):
                assert rec[field][2 * p.I[a] + t] == rec[field][2 * p.I[b] + t]
        for j in (0, 1):
            first = rec["top"][j][0]
            x, y = rec["values"][j]
            original[n, j] = first == ord(w[3 * j]) - 33 and x > y
        target = ord(w[3 * (1 - t)]) - 33
        for k in range(32):
            a = 2 * k + t
            s = rec["letters"][a][target - 32]
            first = rec["top"][a][0]
            x, y = rec["values"][a]
            gaps[k, n] = s - (y if first == target else x)
            assert (gaps[k, n] > 0) == (first == target and x > y)
    return original, gaps


def test_projection_damage_is_required_even_when_the_row_works():
    study = pivot_content.Study()
    raw = [
        {
            "early": list(range(25, 32)),
            "geometry": [[[1, 1, 0]] * 4] * 2,
            "reads": [[i, *[[1.0, 1.0] for _ in range(4)]] for i in range(32, 40)],
            "index": [[35, 63, 4], [39, 63, 4]],
            "projections": [
                [i, *[[1.0, 1.0] for _ in range(4)]] for i in range(32, 40)
            ],
        }
        for _ in range(96)
    ]
    for row in raw[-1]["projections"]:
        if row[0] in (35, 39):
            row[1][0] = 0
    a, b = r.components(raw, study)
    assert not a["pass"] and b["pass"]
    assert a["projections"]["value.0"]["affected"] == [95, 96]
    raw[0]["index"][0][-1] = 3
    with pytest.raises(ValueError, match="final attention coverage"):
        r.components(raw, study)
    del raw[0]["index"]
    with pytest.raises(ValueError, match="final attention coverage"):
        r.components(raw, study)
    assert all(min(entry["affected"]) == 96 for entry in a["cuts"].values())


@pytest.mark.parametrize("key", (*p.GROUPS, "parts"))
def test_shards_readouts_and_no_condition_selected_after_scoring(key):
    study = pivot_content.Study() if key == "parts" else p.Study(key)
    d = preflight.read(p.ROOT / f"pivot-{key}.json")
    assert d == r.main(key)
    shards = [
        preflight.read(p.ROOT / f"pivot-{study.GROUPS[0]}" / f"{key}-{j}.json")
        for j in range(3)
    ]
    for c, words in enumerate(study.panels()):
        row = d["cohorts"][study.GROUPS[c]]
        for j, l in enumerate("AB"):
            if key == "parts":
                assert all(a["indexed_keys"] == 63 + j for a in row["audit"][l])
            for t in range(2):
                correct, gaps = recount(shards, words, 64 * c + 32 * j, t)
                wins = (gaps > 0).astype(int)
                for name, k in p.I.items():
                    rep = row["scores"][l][name]
                    assert wins[k].sum() == rep["other"][t]
                    assert abs(gaps[k].mean() - rep["target_gap"][t]) < 1e-8
                joint = row["joint"][l][t]
                assert correct.all(1).sum() == joint["original_both"]
                complete = (
                    correct[:, t]
                    & (wins[9] == 1)
                    & (wins[[8, 11, 12, 13, 14]].sum(0) == 0)
                )
                assert complete.sum() == joint["controlled"]
                # Numeric slot order, reconstructed without p.I or p.terms.
                cells = [6, 10, *range(15, 28), 9]
                for e in (0, 1):
                    start = 8 * e
                    off, m, s, on = [wins[cells[start + k]] for k in (0, 1, 6, 7)]
                    complete &= (
                        (off == 0)
                        & (s == 1)
                        & (m == 0)
                        & (on == 1)
                        & (wins[28 + 2 * e] == 1)
                    )
                    for data, measure in ((wins, "wins"), (gaps, "margin")):
                        v = data[cells[start : start + 8]]
                        deltas = {
                            "sender.add": v[6] - v[0],
                            "sender.drop": v[7] - v[1],
                            "middle.add": v[1] - v[0],
                            "middle.drop": v[7] - v[6],
                            "prefer": v[6] - v[1],
                            "joint": v[7] - v[0],
                        }
                        effects = {f"{name}.{e}": diff for name, diff in deltas.items()}
                        for b in (0, 1):
                            for name, up, lo in (
                                ("a.add", 4, 0),
                                ("a.drop", 6, 2),
                                ("b.add", 2, 0),
                                ("b.drop", 6, 4),
                            ):
                                effects[f"{name}.{e}{b}"] = v[b + up] - v[b + lo]
                        for name, diff in effects.items():
                            q = row["tests"][f"{l}.{name}.{t}.{measure}"]
                            assert abs(q["mean"] - diff.mean()) < 1e-8
                            assert np.allclose(q["panels"], diff.reshape(4, 24).mean(1))
                assert np.flatnonzero(complete).tolist() == joint["indices"]
                for branch, bit in (("a", 4), ("b", 2)):
                    matches = np.ones(96, bool)
                    for n, k in enumerate(cells):
                        matches &= wins[k] == int(bool(n & bit))
                    assert (
                        np.flatnonzero(complete & matches).tolist()
                        == joint["subsets"][branch]["indices"]
                    )
    for k, v in d["replicated"].items():
        assert v == all(panel["verdict"][k] for panel in d["cohorts"].values())
