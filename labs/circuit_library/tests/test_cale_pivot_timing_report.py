import copy
import json
from collections import Counter

import pytest

from experiments.cale import pivot_timing_report as r

p = r.p


def frozen():
    return p.preflight.read(p.ROOT / "pivot-timing.json")


def test_complete_reconstruction_and_gate_locality():
    z = frozen()
    assert z == r.main()
    tests = {k: {"pass": True} for k in z["cohorts"]["271"]["tests"]}
    gates = {"A": {"pass": True}, "B": {"pass": True}}
    assert all(r.verdict(gates, tests).values())
    tests["A.tail0.remove.1.margin"]["pass"] = False
    assert {k for k, v in r.verdict(gates, tests).items() if not v} == {"A.tail0.1"}
    gates["B"]["pass"] = False
    keys = {k for k, v in r.verdict(gates, tests).items() if v}
    assert not any(k.startswith(("B.", "wording.")) for k in keys)
    assert "direction.A" in keys and "direction.B" not in keys


def shards():
    return [
        p.preflight.read(p.ROOT / "pivot-271" / f"timing-{j}.json") for j in range(3)
    ]


def test_reject_mismatched_prompt_order_and_replay(tmp_path):
    folder = tmp_path / "pivot-271"
    folder.mkdir()
    for j, o in enumerate(shards()):
        if j == 0:
            o["words"][32], o["words"][33] = o["words"][33], o["words"][32]
        (folder / f"timing-{j}.json").write_text(json.dumps(o))
    with pytest.raises(ValueError, match="timing identity"):
        r.load(tmp_path)
    rec = copy.deepcopy(shards()[2]["scores"][-1])
    rec["letters"][2 * p.I["block.101"] + 1][2] += 1
    with pytest.raises(ValueError, match="restoration"):
        r.rr.validate(rec, p.ARMS, p.REPLAYS)


def test_full_vocabulary_profiles_paired_by_word():
    z = frozen()
    raw = shards()
    for panel, g in enumerate(("271", "272")):
        group = z["cohorts"][g]
        assert group["words"] == p.panels()[panel]
        for t in (0, 1):
            matches = {b: Counter() for b in p.BITS}
            directional = [[], []]
            for row, w in enumerate(group["words"]):
                q = raw[row % 3]
                left, right = ord(w[0]) - 33, ord(w[3]) - 33
                original = (left, right)[t]
                opposite = (right, left)[t]
                pair = []
                for j, label in enumerate(("A", "B")):
                    k = panel * 64 + 32 * j + row // 3
                    assert q["words"][k] == w
                    rec = q["scores"][k]
                    best = [
                        tok[0] if a > b else None
                        for tok, (a, b) in zip(rec["top"], rec["values"], strict=True)
                    ]
                    bits = "".join(
                        str(int(best[16 + 4 * i + t] == opposite)) for i in range(8)
                    )
                    side = group["profiles"][label][t]
                    assert bits == side["rows"][row]
                    assert side["native"][row] == int(best[t] == original)
                    pair.append(bits)
                    directional[j].append(int(bits[7]) - int(bits[6]))
                for i, b in enumerate(p.BITS):
                    matches[b][
                        ("neither", "B_only", "A_only", "both")[
                            int(pair[0][i]) * 2 + int(pair[1][i])
                        ]
                    ] += 1
            for b, m in matches.items():
                assert {k: v[t] for k, v in group["cross_prompt"][b].items()} == {
                    k: m[k] for k in ("neither", "A_only", "B_only", "both")
                }
            if t == 0:
                assert group["tests"]["wording.tail.wins"]["mean"] == pytest.approx(
                    (sum(directional[0]) - sum(directional[1])) / 96, abs=1e-8
                )
