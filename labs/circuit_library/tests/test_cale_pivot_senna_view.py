import numpy as np
import pytest

from experiments.cale import pivot_senna_view as view


def test_show_only_the_locked_writers_scores_on_heldout_cells():
    a = np.ones((24, 2, 3, 73))
    p = view.p
    doc = {
        "winner": p.WRITES[9],
        "ratios": a.tolist(),
        "first_half": [[p.WRITES[0]] * 2] * 24,
        "rows": [
            {
                "row": i,
                "placement": z,
                "cue": p.CUE[p.position(i)][0],
                "code": p.CODES[i // 2 % 3][z],
                "block": i // 6 + 1,
                "alignment": [1.0, 1.0],
                "passed": True,
                "paired": True,
                "full": -0.5,
                "contrasts": {},
            }
            for i in range(12, 24)
            for z in range(2)
        ],
    }
    view_data = view.payload(doc)
    assert view_data["winner"] == 9
    assert all(("gaps" in r) == (i >= 24) for i, r in enumerate(view_data["cells"]))
    doc["rows"][0]["row"] = 14
    with pytest.raises(ValueError, match="selection"):
        view.payload(doc)
    doc["first_half"][0][0] = p.WRITES[-1]
    with pytest.raises(ValueError, match="boundary"):
        view.payload(doc)
