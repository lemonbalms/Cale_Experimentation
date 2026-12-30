"""Identify the two old errors independently of the selective GPU replay."""

import hashlib
import json

import numpy as np
import pytest

from experiments.cale import pivot_cocoa as p


@pytest.mark.skipif(not (p.ROOT / "pivot-532").exists(), reason="requires local trace")
def test_trace_selects_largest_old_error_and_repairs_only_rounded_mismatches():
    jobs = []
    for j in range(3):
        file = p.ROOT / "pivot-525" / f"cocoa-{j}.json"
        buf = file.read_bytes()
        jobs.append((json.loads(buf)["rows"], hashlib.sha256(buf).hexdigest()))
    for letter, block, odd, kind in (("A", 0, 0, "scale"), ("C", 1, 1, "direct")):
        errs = []
        for k, pair in enumerate(p.pairs()[96 * block : 96 * (block + 1)]):
            n = 2 * (k // 3) + int(pair[0][-1] != letter)
            for i in range(8 * block + odd, 8 * (block + 1), 2):
                z = jobs[k % 3][0][i]["routes"]["c116"]["records"]["raw_own"]
                q = z["norms"][n][1]
                native = z["rows"][n][1] - z["rows"][n][0] if odd else q[4] - q[3]
                predicted = z["forecast"][n][5][1] if odd else q[-1]
                errs.append((abs(native - predicted), k % 3, i, n, native, predicted))
        err, j, i, n, y, est = max(errs)
        assert len(errs) == 384 and err**2 / sum(t[0] ** 2 for t in errs) > 0.89
        result = json.loads((p.ROOT / "pivot-532" / f"replay-{j}.json").read_bytes())
        assert (result["worker"], result["frame"], result["row"], result["kind"]) == (
            j,
            i,
            n,
            kind,
        )
        assert result["sha256"] == jobs[j][1]
        assert result["native"] == result["repaired"]
        assert result["native"][kind] == y and result["predicted"][kind] == est
        events = result["events"]
        assert len(events) == len({(z["end"], z["coord"]) for z in events})
        assert all(
            0 <= z["coord"] < 2048 and z["native"] != z["rounded"] for z in events
        )
        rec = jobs[j][0][i]["routes"]["c116"]["records"]["raw_own"]
        for end in (0, 1):
            side = [z for z in events if z["end"] == end]
            assert len(side) == result["misses"]["increment64"][end]
            assert sum(len(z["streams"]) for z in side) == rec["misses"][n][10 + end]
        assert all(
            np.isfinite(z["inject_one"]) and np.isfinite(z["correct_one"])
            for z in events
        )
