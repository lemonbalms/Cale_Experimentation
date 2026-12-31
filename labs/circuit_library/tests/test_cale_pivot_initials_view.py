"""Check displayed counts and calculated denominators, including tied origins."""

import json

import numpy as np
import pytest

from experiments.cale import pivot_initials_view as ui


def test_current_tables_do_not_expose_raw_rows():
    root = ui.p.ROOT
    if not (root / "pivot-initials-replay.json").exists():
        pytest.skip("private evidence")
    a, b = [
        json.loads((root / f"pivot-initials{k}.json").read_bytes())
        for k in ("", "-replay")
    ]
    out = ui.payload(a, b)
    for cell in out["cells"]:
        for s, side in enumerate(cell["sides"]):
            rows = side["choices"]
            for k, x in rows.items():
                assert rows["native"]["won"] + x["gained"] - x["lost"] == x["won"]
                assert 0 <= x["matched"] <= x["goalChanges"] <= 768
                assert 0 <= x["won"] + x["ties"] <= 768
                for letter in "UCAD":
                    total, retained, added, shared, stems = x[letter]
                    assert (
                        total == retained + added and shared <= total and stems <= total
                    )
                assert np.isfinite(side["values"][k])
            assert (
                rows["native"]["U"][:1]
                == cell["sides"][1 - s]["choices"]["donor"]["U"][:1]
            )
            assert side["values"]["native"] == 0 and side["values"]["donor"] == 1
    for g in out["history"].values():
        for s in (0, 1):
            for k, z in g["pooled"]["sides"][s]["choices"].items():
                for name, n in z.items():
                    assert (
                        sum(q["sides"][s]["choices"][k][name] for q in g["groups"]) == n
                    )
    page = ui.render(a, b)
    assert page == (root / "pivot-initials.html").read_text()
    assert all(
        x not in page
        for x in ("__DATA__", "nativeHash", "chain-", "directions-", "http:", "https:")
    )
    lines = ui.baseline(a) + ui.routes(a) + ui.history(b)
    assert (root / "PIVOT_INITIALS_TABLES.md").read_text() == "\n".join(lines) + "\n"
    for row in lines:
        if row.startswith("|"):
            if "| --- " in row or row.startswith(("| 조건 ", "| 대상 ")):
                size = row.count("|")
            assert row.count("|") == size
