import pytest


def test_rounding_before_activation_changes_result():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_lagflow_precision as g

    x = t.arange(-64, 64, dtype=t.float32).reshape(1, 32, 4).bfloat16()
    w = t.tensor([[0.1, 0.5, -0.3, -0.25]], dtype=t.bfloat16).expand(32, 4)
    saved = w[:, 2].clone()
    h = g.explicit(x, w, saved)
    exp = t.nn.functional.silu((x.float() * w.float()).sum(-1).bfloat16())
    assert h.equal(exp)
    assert not h.equal(g.g.arithmetic(x, w, saved))
    assert g.CALLS[-4:] == (448, 320, 448, 320)


def test_independent_endpoint_and_arithmetic_counts():
    from experiments.cale import pivot_lagflow_precision_report as r

    path = r.p.ROOT / "pivot-lagflow-precision.json"
    if not path.exists():
        pytest.skip("requires replay")
    import json

    import numpy as np

    doc = json.loads(path.read_bytes())
    obs = np.zeros(2)
    mismatched = 0
    for j in range(3):
        z = json.loads((r.p.ROOT / f"pivot-786-precision/chain-{j}.json").read_bytes())
        raw = json.loads((r.p.ROOT / f"pivot-786/chain-{j}.json").read_bytes())
        for row, old in zip(z["rows"], raw["rows"], strict=True):
            obs += np.array(row["rounded"])[..., 0].sum(0)
            pairs = np.array(row["scores"])
            for i, arm in enumerate(r.p.BASE):
                assert row["scores"][i] == old["scores"][i]
                expected = np.asarray(old["scores"][r.p.ARMS.index("m5." + arm)])
                mismatched += int(np.any(expected != pairs[i + 4], axis=-1).sum())
    assert obs.tolist() == [
        sum(t["after"] for t in doc["groups"] if t["field"] == k)
        for k in ("key", "value")
    ]
    assert mismatched == doc["differentReadouts"]
