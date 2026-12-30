import numpy as np
import pytest

from experiments.cale import pivot_ribbon_report as r


def test_localization_requires_rescue_and_exceeds_the_other_streams():
    x = {"verdict": {"core": {"pass": True}}}
    last = {k: {"T": np.full((96, 2), k == "core")} for k in r.p.DIRECTIONS}
    r.comparisons(last, 1, x)
    assert x["localized"]
    last["side"] = last["core"]
    r.comparisons(last, 1, x)
    assert not x["localized"]


def test_rejects_wrong_calibration_before_scoring():
    with pytest.raises(ValueError, match="projection source"):
        r.validate({"digest": "other"}, 0)
