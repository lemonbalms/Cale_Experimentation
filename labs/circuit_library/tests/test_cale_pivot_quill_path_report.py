import json

import numpy as np
import pytest

from experiments.cale import pivot_quill_path_report as r


def test_dose_errors_only_invalidate_their_own_intervention():
    a = np.ones((96, 3, 4, 2))
    a[3, 2, 1, 1] = 1.031
    m = r.audit(a)
    assert [v["over"] for v in m.values()] == [0, 0, 1]
    a[5, 0, 1, 0] = 0
    with pytest.raises(ValueError, match="zero length"):
        r.audit(a)
    a[5, 0, 1, 1] = 0
    assert r.audit(a)["equal"]["over"] == 0


def test_rebuild_each_condition_before_attributing_a_path():
    parent = json.loads((r.p.ROOT / "pivot-quill.json").read_text())
    saved = json.loads((r.p.ROOT / "pivot-quill-path.json").read_text())
    assert r.main() == saved
    count = 0
    for group, rows in saved["groups"].items():
        assert "verdict" not in rows["first"]
        for cue in r.p.FRAMES[:2]:
            cell = rows[cue]
            for name, stat in cell["tests"].items():
                count += 1
                test, comp, metric, _ = name.split(".")

                def value(k, table=cell["outcomes"], metric=metric):
                    return table[k][metric]

                x = {
                    "equal": value("columns") - value("equal"),
                    "parallel": value("columns" if comp == "raw" else "cross")
                    - value("parallel"),
                    "rest": value("rest")
                    - value("clean" if comp == "raw" else "other"),
                }[test]
                assert stat["mean"] == pytest.approx(x, abs=1e-8)
            for name, v in cell["verdict"].items():
                support = all(
                    min(z["panels"] + z["lower"]) > 0
                    for k, z in cell["tests"].items()
                    if k.startswith(name + ".")
                )
                assert v == (
                    parent["groups"][group][cue]["verdict"]["columns"]
                    and support
                    and not cell["dose"][name]["over"]
                )
    assert count == 80
