import json

import pytest

from experiments.cale import pivot_stride_view as view


def test_every_decision_and_source():
    html = view.build()
    assert html == (view.ROOT / "pivot-stride.html").read_text()
    assert not any(
        x in html for x in ("http:", "https:", "@@DATA@@", "fetch(", "localStorage")
    )
    raw = json.loads(html.split('type="application/json">')[1].split("</script>", 1)[0])
    assert list(raw) == ["328", "329", "330", "331"]
    count = 0
    for data in raw.values():
        assert len(data["top"]) == 96 and len(data["arms"]) == 17
        for i, pair in enumerate(data["pairs"]):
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
    assert count == 26112


def test_view_fails_closed_on_changed_digest(monkeypatch):
    read = view.r.read

    def changed(*args, **kw):
        rows, _, *tail = read(*args, **kw)
        return rows, {}, *tail

    monkeypatch.setattr(view.r, "read", changed)
    with pytest.raises(ValueError, match="unverified source"):
        view.collect()
