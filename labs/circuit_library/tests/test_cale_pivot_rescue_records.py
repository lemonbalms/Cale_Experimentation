"""Check the public summaries directly from top-2 records and alphabet scores."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from experiments.cale import pivot_rescue as p
from experiments.cale import pivot_rescue_view as viewer

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "cale"


def test_offline_view_has_only_verified_inputs():
    html = (ROOT / "pivot-rescue.html").read_text()
    assert html == viewer.build()
    assert "script src" not in html and "@@ROWS@@" not in html


@pytest.mark.parametrize("key", ["paired", "challenge"])
def test_all_margins_winners_recovery_and_omissions(key):
    summary = p.references()
    groups = p.groups(key, summary)
    n = len(groups[0])
    names = (*p.ARMS, "native")
    obj = json.loads((ROOT / f"pivot-rescue-{key}.json").read_text())
    counts = Counter()
    seen = set()
    for file in obj["hashes"]:
        shard = json.loads((ROOT / file).read_text())
        for record in shard["records"]:
            item = record["item"]
            cohort, i = divmod(item, n)
            label = "AB"[cohort]
            c = obj["cohorts"][label]
            shift = record["shift"]
            assert (item, shift) not in seen
            seen.add((item, shift))
            native = shard["natural"][shard["batches"].index(item // 16)]
            z = record["scores"]
            words = groups[cohort][i]
            for u, w in enumerate(words):
                correct = ord(w[-1]) - 33
                donor = ord(words[(u + shift) % 4][-1]) - 65
                rest = [
                    ord(v[-1]) - 65
                    for v in words
                    if v[-1] != w[-1] and ord(v[-1]) - 65 != donor
                ]
                for j, arm in enumerate(names):
                    data, idx = (
                        (z, 4 * j + u) if j < 16 else (native, 4 * (item % 16) + u)
                    )
                    top, second = data["top"][idx]
                    a, b = data["values"][idx]
                    alphabet = data["letters"][idx]
                    winner = top if a > b else None
                    for k, val in ((top, a), (second, b)):
                        if 32 <= k < 58:
                            assert val == alphabet[k - 32]
                    gap = alphabet[correct - 32] - (b if top == correct else a)
                    assert (gap > 0) == (winner == correct)
                    counts[label, shift, arm, "correct"] += int(gap > 0)
                    counts[label, shift, arm, "ties"] += int(a == b)
                    if key == "challenge" and u == 0:
                        case = c["cases"][i]
                        assert case["screen"]["word"] == w
                        assert case["arms"][arm]["lead"][shift - 1] == gap
                        assert case["arms"][arm]["winner"][shift - 1] == winner
                    if key == "paired":
                        effect = alphabet[donor] - sum(alphabet[k] for k in rest) / 2
                        if j == 0:
                            clean = effect
                        counts[label, arm, i % 4] += effect - clean
    assert len(seen) == 2 * n * (3 if key == "challenge" else 1)
    for label, c in obj["cohorts"].items():
        for s, audit in enumerate([c["audit"]] if key == "paired" else c["audit"], 1):
            for arm in names:
                for col in ("correct", "ties"):
                    assert counts[label, s, arm, col] == audit["outcomes"][arm][col]
                if key == "paired":
                    assert np.allclose(
                        [counts[label, arm, k] / 384 for k in range(4)],
                        c["means"]["margin"][arm],
                        atol=1e-10,
                        rtol=0,
                    )
        if key == "challenge":
            for kind in ("error", "positive", "unstable"):
                cases = [case for case in c["cases"] if case["class"] == kind]
                assert len(cases) == c["strata"][kind]["n"]
                for arm in names:
                    expected = sum(
                        case["arms"][arm]["winner"] == [32] * 3 for case in cases
                    )
                    assert c["strata"][kind]["arms"][arm]["all"] == expected
        else:
            for t in c["tests"].values():
                assert t["pass"] == (min(t["panels"] + t["lower"]) > 0)
