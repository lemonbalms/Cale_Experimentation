import json

import pytest

from experiments.cale import pivot_splice_view as v


def test_splice_view_rebuilds_six_panels_from_checked_files():
    out = v.build()
    assert out == (v.ROOT / "pivot-splice.html").read_text()
    assert not any(
        s in out for s in ("@@DATA@@", "https:", "http:", "fetch(", "localStorage")
    )
    panels = json.loads(
        out.split('type="application/json">')[1].split("</script>", 1)[0]
    )
    assert list(panels) == list(map(str, range(312, 318)))
    assert len({frozenset(w) for p in panels.values() for w in p["words"]}) == 576
    gate = json.loads((v.ROOT / "pivot-splice.json").read_text())["cohorts"]["313"][
        "gate"
    ]["A"]
    gate["sides"][0]["wins"] -= 1
    with pytest.raises(ValueError, match="native accuracy"):
        v.check_native(panels["313"], "A", gate)


def test_fail_closed_on_modified_splice_shard(tmp_path):
    for path in ("pivot-splice.json", "pivot-312/splice-0.json"):
        file = tmp_path / path
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_bytes((v.ROOT / path).read_bytes() + b" ")
    with pytest.raises(ValueError, match="raw digest"):
        v.collect(v.splice, v.splice.p.Study(), tmp_path)
