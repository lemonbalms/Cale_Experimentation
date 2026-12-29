import json

import pytest

from experiments.cale import pivot_conduit_view as view


def test_every_decision_and_source():
    html = view.build()
    assert html == (view.ROOT / "pivot-conduit.html").read_text()
    assert not any(
        x in html for x in ("http:", "https:", "@@DATA@@", "fetch(", "localStorage")
    )
    raw = json.loads(html.split('type="application/json">')[1].split("</script>", 1)[0])
    assert list(raw) == ["332", "333", "334", "335", "336", "337"]
    count = 0
    for data in raw.values():
        assert len(data["top"]) == 96 and len(data["arms"]) == 17
        for i, pair in enumerate(data["pairs"]):
            for stage in data["share"][i]:
                for direction in stage:
                    for row in direction:
                        assert len(row) == 32 and abs(sum(row) - 100000) <= 16
            for j in range(17):
                for r in [0, 1]:
                    for c in [0, 1]:
                        top = data["top"][i][j * 4 + r * 2 + c]
                        for key, ch in [
                            ("own", pair[r][3 * c]),
                            ("donor", pair[1 - r][-1]),
                        ]:
                            assert (data[key][i][j][r][c] > 0) == (top == ord(ch) - 33)
                        count += 1
    assert count == 39168


def test_view_fails_closed_on_changed_digest(monkeypatch):
    read = view.r.read

    def changed(*args, **kw):
        study, rows, _, *tail = read(*args, **kw)
        return study, rows, {}, *tail

    monkeypatch.setattr(view.r, "read", changed)
    with pytest.raises(ValueError, match="unverified source"):
        view.collect()
