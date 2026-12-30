import json

import numpy as np
import pytest

from experiments.cale import pivot_weave_report as r


def additive(weights):
    total = sum(weights)
    out = {
        str(i): np.array(
            [
                total
                - 2 * sum(w for w, b in zip(weights, r.p.BITS, strict=True) if b & i)
            ]
        )
        for i in range(8)
    }
    for name in r.p.MIX[8:]:
        out[name] = out["0"].copy()
    return out


def test_recover_each_context_including_complementary_prefix():
    for weights in ([0, 0, 0, 2], [1, -0.2, 0.4, 0.1], [0, 1, 0, 0]):
        t, s = r.allocate(additive(weights))
        for name, w in zip(r.p.SOURCES, weights, strict=True):
            assert s[name][0] == pytest.approx(w)
            assert t[name + ".single"][0] == pytest.approx(w)
        assert len(t) == 39


def test_controls_or_rounding_can_veto_effect():
    y = additive([0, 1, 0, 0])
    data = r.contrasts(y, y)
    tests = {
        m + "." + k: {"pass": v.item() > 0}
        for k, v in data.items()
        for m in ("last", "cue")
    }
    c = dict.fromkeys(r.p.CONTROLS, True)
    v = r.decide(tests, c, True)
    assert all(v["sources"]["residual"].values()) and all(v["precision"].values())
    c["residual"] = False
    assert not r.decide(tests, c, True)["sources"]["residual"]["controlled"]
    c["residual"] = True
    tests["last.precise.residual.single"]["pass"] = False
    assert not r.decide(tests, c, True)["sources"]["residual"]["positive"]
    assert not r.decide(tests, c, False)["total"]


def test_shared_nonlinear_response_and_baselines_cancel():
    y = {
        r.p.label(k, h): {"diff": np.array([[2.0, 4.0]]) + a**2}
        for k in r.p.MIX
        for a, h in enumerate(r.p.CORNERS)
    }
    assert not any(r.residual(y, "diff").values())
    y["0.z"]["diff"][0, 0] += 2
    assert r.residual(y, "diff")["0"].item() == 1


def test_replay_observed_and_complementary_corners():
    assert r.main() == json.loads((r.p.ROOT / "pivot-weave.json").read_text())
