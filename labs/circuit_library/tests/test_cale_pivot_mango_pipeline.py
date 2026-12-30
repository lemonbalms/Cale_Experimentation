"""Run the numerical pipeline with one failure on the last wording of panel two."""

import json

import numpy as np
import pytest

from experiments.cale import pivot_mango_report as r
from experiments.cale import pivot_mango_view as viewer

p = r.p


def fixture(monkeypatch):
    def make(_, i, g, k):
        z = {k: np.zeros((96, 2, *shape)) for k, shape in r.data.SHAPES.items()}
        z["cube"][:, :, :, :, 0] = 10
        z["cube"][:, :, :, 0, 1] = 12
        z["cube"][:, :, :8, 1, 1] = 14
        z["cube"][:, :, 8:, 1, 1] = 13
        if i == 31 and g == "c116" and k == "raw":
            z["cube"][:, 0, 8, 1, 1] = 14
        z["exact"] = z["cube"][:, :, 8]
        z["round"] = z["exact"][:, :, 1]
        z["live"] = z["live_head"] = z["cube"][:, :, 0, 1]
        z["delta"][:, :, 1] = 1
        if k == "static":
            z["cube"][:] = 0
        return z

    monkeypatch.setattr(r.data, "load", lambda root: (None, {}))
    monkeypatch.setattr(
        r.data, "context", lambda jobs, i, g: (None, {"baseline": {"eligible": True}})
    )
    monkeypatch.setattr(r, "frame", make)
    return r.main()


def test_require_all_wordings_and_keep_origins_separate(monkeypatch, tmp_path):
    d = fixture(monkeypatch)
    monkeypatch.setattr(p, "spec", lambda: {"plan": "test"})
    dst = tmp_path / "pivot-mango.json"
    (tmp_path / "pivot-mango.html.in").write_text("__DATA__")
    dst.write_text(json.dumps({**d, "spec": p.spec()}))
    assert json.loads(viewer.build(tmp_path))["counts"] == d["counts"]
    dst.write_text(json.dumps({"count": d["count"] - 1, "spec": p.spec()}))
    with pytest.raises(ValueError, match="verified inputs"):
        viewer.build(tmp_path)
    assert d["count"] == 12800 and len(d["panels"]) == 160
    assert d["counts"]["B.last.c116.raw"]["pos"]["head_vs_native"] == 7
    assert d["counts"]["D.last.c116.raw"]["pos"]["head_vs_native"] == 8
    assert d["counts"]["B.last.c129.raw"]["pos"]["head_vs_native"] == 8
    row = d["panels"]["BD2.B.last.c116.raw"]
    assert row["results"]["head"]["rms"] == 0.5
    assert row["results"]["native"]["rms"] == 1
    assert row["intervals"]["sse.head"] == [0.25] * 3
    assert row["results"]["head"]["fixed"] == 0.25
    assert row["endpoint_disagreements"] == 288
    no_power = d["panels"]["BD2.B.last.c116.static"]["results"]["head"]
    assert no_power["relative"] is no_power["fixed"] is None and not no_power["pass"]
