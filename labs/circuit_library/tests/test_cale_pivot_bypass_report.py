import json

import numpy as np
import pytest

from experiments.cale import pivot_bypass_report as r


def test_interaction_is_allocated_only_among_participating_writes():
    a = np.array([8.0, 2.0])
    scores = [a - 2 * (x & 1) - 6 * int(x & 6 == 6) for x in range(16)]
    total, insert, repair, order = r.allocate(scores)
    assert total.tolist() == [8, 8]
    assert [v[0] for v in insert] == [2, 0, 0, 0]
    assert [v[0] for v in repair] == [2, 6, 6, 0]
    assert [v[0] for v in order] == pytest.approx([2, 3, 3, 0])


def test_nested_cubes_share_exact_global_endpoints():
    names = {k for k, _ in r.p.codes()}
    for i in (1, 3):
        for pin in (0, 1):
            for bg in (0, 1):
                keys = r.indices(pin, i, bg)
                assert len(set(keys)) == 16 and set(keys) <= names
                assert keys[0] == f"{pin}.{(15 ^ (1 << i)) if bg else 0}"
                assert keys[15] == f"{pin}.{15 if bg else 1 << i}"


def test_all_recorded_crossed_endpoints_and_rankings_replay():
    root = r.p.ROOT
    saved = json.loads((root / "pivot-bypass.json").read_text())
    assert r.main() == saved
    assert saved["selected"]["site"] == max(saved["minimum"], key=saved["minimum"].get)
    row = json.loads((root / "pivot-393/bypass-0.json").read_text())["rows"][0]
    old = json.loads((root / "pivot-391/bilinear-0.json").read_text())["rows"][0]
    row["0.15"]["letters"][0][0] += 1
    with pytest.raises(ValueError, match="pinned endpoints"):
        r.validate(row, old)
