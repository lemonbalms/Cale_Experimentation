"""Replay the archived exploratory controls, including original and restored scores."""

from copy import deepcopy

import numpy as np
import pytest

from experiments.cale import readmap as p


def test_physical_trial_recomputes_every_pair_and_check():
    result = p.main(p.ROOT)
    assert result == p.preflight.read(p.ROOT / "readmap-report.json")
    assert len(result["hashes"]) == 6 and len(result["effects"]) == 14
    assert result["effects"]["clean"] == result["effects"]["restore"]
    src, _, _ = p.collect(p.ROOT, "238")
    for tag in p.TAGS:
        raw = []
        controls = []
        for j, row in enumerate(src):
            x = row[tag]
            a, b = map("ABCD".index, ["AB", "AC", "AD", "BC", "BD", "CD"][j % 6])
            raw.append((x["u1"][b] - x["u1"][a]) - (x["l"][b] - x["l"][a]))
            controls.append(
                [
                    v[y] == max(v) and v.count(v[y]) == 1
                    for v, y in zip(
                        [x[str(i)] for i in range(4)], [a, b, b, a], strict=True
                    )
                ]
            )
        assert result["effects"][tag]["swing"] == round(sum(raw) / 96, 8)
        assert result["effects"][tag]["wins"] == np.sum(controls, axis=0).tolist()


@pytest.mark.parametrize("key", ["fit", "basis", "copy", "energy"])
def test_mismatched_weight_controls_stop_the_audit(key, monkeypatch):
    read = p.preflight.read

    def change(path):
        v = read(path)
        if path.parent.name == "readmap-245a" and path.name == "map-0.json":
            v = deepcopy(v)
            if key == "basis":
                v["basis"]["31"]["patch"] = "altered"
            elif key == "energy":
                v["energy"]["35"][0][0] = [0.6, 0.6, 0.6]
            elif key == "copy":
                v["rows"][0]["restore"]["l"][0] += 1.0
            else:
                v["fit"] = "0" * 64
        return v

    monkeypatch.setattr(p.preflight, "read", change)
    with pytest.raises(ValueError):
        p.main(p.ROOT)
