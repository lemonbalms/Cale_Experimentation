"""Rendering must verify shards and contain only fixed data and local scripts."""

import json
from pathlib import Path

import pytest

from experiments.cale import pivot_value_view as v


def test_v_view_is_offline_and_reproducible():
    out = v.build()
    assert out == (v.ROOT / "pivot-value.html").read_text()
    assert not any(
        token in out
        for token in (
            "@@DATA@@",
            "https:",
            "http:",
            "fetch(",
            "localStorage",
            "directions-",
        )
    )
    obj = json.loads(out.split('type="application/json">')[1].split("</script>", 1)[0])
    assert list(obj) == [str(k) for k in range(300, 306)]
    assert len({frozenset(w) for d in obj.values() for w in d["words"]}) == 576


def test_v_view_rejects_changed_raw_bytes(tmp_path):
    study = v.pivot_value.Study()
    for file in ("pivot-vsplit.json", "pivot-300/vsplit-0.json"):
        dest = Path(tmp_path) / file
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes((v.ROOT / file).read_bytes() + b" ")
    with pytest.raises(ValueError, match="raw digest"):
        v.scores(study, tmp_path)
