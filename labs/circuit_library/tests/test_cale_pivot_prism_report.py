import json
from copy import deepcopy

import pytest

from experiments.cale import pivot_prism_report as r


def test_all_heads_have_a_real_native_and_reversed_trajectory():
    root = r.p.ROOT
    saved = json.loads((root / "pivot-prism.json").read_text())
    assert saved == r.main()
    for k, h in saved["selected"].items():
        values = [
            min(saved["cells"][c]["J"][f"h{i}"]["ratio"][k] for c in saved["order"])
            for i in range(32)
        ]
        assert h == values.index(max(values))
    before = json.loads((root / "pivot-386/port-0.json").read_text())["rows"][0]
    row = json.loads((root / "pivot-388/prism-0.json").read_text())["rows"][0]
    bad = deepcopy(row)
    bad["h17"]["response"][1][1] = [1, 10, 2]
    with pytest.raises(ValueError, match="factor identity"):
        r.validate(bad, before)
    row["undo"]["scores"]["letters"][0][0] += 1
    with pytest.raises(ValueError, match="all arms"):
        r.validate(row, before)
