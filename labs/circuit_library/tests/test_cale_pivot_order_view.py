import json

import pytest

from experiments.cale import pivot_order_view as v


def test_decision_view_rebuilds_all_six_samples():
    h = v.build()
    assert h == (v.ROOT / "pivot-order.html").read_text()
    assert not any(
        t in h for t in ("http:", "https:", "@@DATA@@", "fetch(", "localStorage")
    )
    data = json.loads(h.split('type="application/json">')[1].split("</script>", 1)[0])
    words = [w for d in data["native"].values() for w in d["words"]]
    for obj in (data["cross"], data["perm"]["data"]):
        words.extend(w for d in obj.values() for pair in d["pairs"] for w in pair)
    assert len(words) == len({frozenset(w) for w in words}) == 960


def test_refuse_altered_order_digest(tmp_path):
    for f in ("pivot-order.json", *(f"pivot-318/order-{j}.json" for j in range(3))):
        path = tmp_path / f
        path.parent.mkdir(exist_ok=True)
        path.write_bytes((v.ROOT / f).read_bytes() + b" ")
    with pytest.raises(ValueError, match="order digest"):
        v.collect(tmp_path)
