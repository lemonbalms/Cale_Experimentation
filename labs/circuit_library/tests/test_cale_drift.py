"""Independent diagnostics: tied choices, mask coherence, grouping and completeness."""

import copy

import numpy as np
import pytest

from experiments.cale import drift_report as r


def example():
    trace = {k: [0, 0, 0.0] for k in r.PROBES}
    trace.update({"load." + k: [5, 0, 0] for k in r.LOADS})
    trace["gate"] = [3, 2, 1.0]
    trace["load.gate"] = [5, 2, 0]
    scores = {}
    masks = {}
    ref = {}
    for i, s in enumerate(r.p.SIDES):
        own = [0, 2, 0, 3 - i * 2]
        alt = [0, 2, 0, 1 + i * 2]
        scores[s] = {k: (alt if k in ("all", "zero") else own) for k in r.p.MODES}
        masks[s] = {
            k: ([r.ALL, 0, r.ALL] if k in ("all", "zero") else [0, r.ALL, r.ALL])
            for k in r.p.MODES
        }
        for x in r.p.TARGETS:
            ref[x + r.p.TARGETS[i]] = [own]
            ref["solo" + x] = [[0, 2, 0, 3]]
    return {
        "trace": trace,
        "different": masks,
        "scores": scores,
        "loads": [12] * 40,
    }, ref


def test_changing_tie_members_is_not_unique_winner_to_unique_winner():
    a = np.array([[1, 1, 0, 0], [0, 0, 2, 1], [1, 2, 3, 4]])
    b = np.array([[0, 1, 0, 1], [1, 0, 2, 1], [2, 0, 1, 0]])
    z = r.compare(a, b)
    assert z["score_changes"] == 3
    assert z["winner_set_changes"] == 2
    assert z["unique_to_unique_changes"] == 1


def test_trace_and_replay_fail_closed():
    item, ref = example()
    r.validate(item, ref, "0")
    corrupt = copy.deepcopy(item)
    corrupt["trace"]["load.gate"][1] = 1
    with pytest.raises(ValueError, match="assignment"):
        r.validate(corrupt, ref, "0")
    corrupt = copy.deepcopy(item)
    corrupt["scores"]["a"]["native"] = [0, 0, 0, 1]
    with pytest.raises(ValueError, match="native replay"):
        r.validate(corrupt, ref, "0")
    corrupt = copy.deepcopy(item)
    corrupt["different"]["b"]["later"][0] = 1 << 40
    with pytest.raises(ValueError, match="layer mask"):
        r.validate(corrupt, ref, "0")
    corrupt = copy.deepcopy(item)
    corrupt["scores"]["a"]["all"] = [0, 0, 0, 2]
    with pytest.raises(ValueError, match="same final state"):
        r.validate(corrupt, ref, "0")


def test_a_single_intermediate_miss_defeats_exact_mediation():
    item, ref = example()
    rows = [(ref, {"0": copy.deepcopy(item)}) for _ in range(96)]
    terms = {}
    with pytest.raises(ValueError, match="both halves"):
        r.grade(rows[:48], "0", terms)
    exact, _ = r.grade(rows, "0", terms)
    assert exact["strict"]["counts"] and not exact["strict"]["isolation"]
    assert (terms["0.zero"] == 1).all()
    assert exact["performance"]["a"]["native"]["D"] == 96
    assert exact["performance"]["b"]["native"]["B"] == 96
    row = rows[1][1]["0"]
    row["different"]["a"]["all"][1] = 1 << 22
    r.validate(row, ref, "0")
    summary, _ = r.grade(rows, "0", {})
    assert not summary["strict"]["counts"]
    assert summary["comparisons"]["all"]["score_changes"] == 0
    assert summary["hidden"]["all"]["differences_by_layer"][22] == 1
