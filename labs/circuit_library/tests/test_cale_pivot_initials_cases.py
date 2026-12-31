"""Post hoc recount of the 16 errors, including failures in the reverse direction."""

import json

import pytest

from experiments.cale import pivot_initials as p


def winner(row):
    return int(row[3]) if row[5] > row[6] else None


def test_native_errors_fixed_and_recreated():
    """Direct per-row audit independent of the analysis array arrangement."""
    root = p.ROOT / "pivot-738"
    if not (root / "chain-2.json").exists():
        pytest.skip("private evidence")
    u = ord("U") - 33
    pairs = []
    for j in range(3):
        job = json.loads((root / f"chain-{j}.json").read_bytes())
        for i, (ctx, n, side) in enumerate(p.ROWS):
            if (ctx, n % 4, side) != (1, 2, 0):
                continue
            a, b = job["rows"][i : i + 2]
            for ix, (gold, *_) in enumerate(a["ids"]):
                pairs.append((gold, [[z[ix] for z in row["scores"]] for row in (a, b)]))
    assert len(pairs) == 768
    assert sum(winner(a[0]) == u for _, (a, b) in pairs) == 16
    assert all(winner(b[0]) != u for _, (a, b) in pairs)

    def counts(key):
        reverse = key.startswith("~") or key == "donor"
        k = p.ARMS.index(key.lstrip("~")) if key != "donor" else 0
        fixed = tied = retained = new = recovered = extra = 0
        for gold, (a, b) in pairs:
            old = winner(a[0]) == u
            fwd = winner((b if reverse else a)[k])
            rev = winner((a if reverse else b)[k])
            fixed += old and fwd == gold
            tied += old and fwd is None
            retained += old and fwd == u
            new += not old and fwd == u
            recovered += old and rev == u
            extra += not old and rev == u
        return fixed, tied, retained, new, recovered, extra

    assert counts("donor") == (15, 1, 0, 0, 16, 0)
    assert counts("word34") == (1, 2, 13, 0, 0, 0)
    assert counts("~word32") == (15, 0, 0, 0, 14, 0)
    assert counts("markers") == (9, 1, 0, 0, 4, 0)
    assert counts("late") == (0, 2, 14, 3, 0, 0)
    assert counts("tail") == (13, 0, 0, 0, 12, 3)
    assert counts("~late") == (14, 1, 0, 0, 14, 3)
    assert counts("mean") == (0, 1, 15, 2, 0, 0)
