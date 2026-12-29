import json

import pytest

from experiments.cale import pivot_state_view as v


def test_state_view_rebuilds_four_panels_from_checked_files():
    out = v.build()
    assert out == (v.ROOT / "pivot-state.html").read_text()
    assert not any(
        s in out for s in ("@@DATA@@", "https:", "http:", "fetch(", "localStorage")
    )
    panels = json.loads(
        out.split('type="application/json">')[1].split("</script>", 1)[0]
    )
    assert list(panels) == list(map(str, range(306, 310)))
    assert len({frozenset(w) for p in panels.values() for w in p["words"]}) == 384


def test_fail_closed_on_modified_state_shard(tmp_path):
    for path in ("pivot-state.json", "pivot-306/state-0.json"):
        file = tmp_path / path
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_bytes((v.ROOT / path).read_bytes() + b" ")
    with pytest.raises(ValueError, match="raw digest"):
        v.collect(v.state, tmp_path)
