import json

import pytest

from experiments.cale import pivot_lattice_report as r


def test_each_control_is_checked_separately():
    arm = {"plus": [1.0, 0.0], "minus": [1.0, 0.0]}
    ok = {"clean": arm, "swap": arm}
    bad = {**ok, "clean": {**arm, "minus": [1.02, 0.07]}}
    row = {"fixed_control": ok, "matrix_control": bad, "geometry": ok}
    d = r.diagnostics([row] * 3)
    assert d["matrix_control"]["passed"] == 3 and not d["matrix_control"]["pass"]
    assert d["geometry"]["passed"] == 6 and d["fixed_control"]["pass"]
    with pytest.raises(ValueError, match="assignments"):
        r.diagnostics([row] * 2)


def test_replay_score_and_unscored_controls():
    d = r.main()
    assert d == json.loads((r.p.ROOT / "pivot-lattice.json").read_text())
    for k, v in d["cells"].items():
        if k.startswith("BD."):
            for scope, decision in v["verdict"].items():
                if decision["specific"]:
                    assert decision["selective"] and decision["effect"]
                    assert v["tests"][f"loss.{scope}.shared.pos"]["pass"]
