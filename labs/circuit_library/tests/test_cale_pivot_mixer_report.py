import json

import numpy as np
import pytest

from experiments.cale import pivot_mixer_report as m


def data(name, scale=1):
    # The changed value shifts by 11, RMS by 3, gate by 2. Only value interacts with RMS.
    sign = 1 if name.endswith("insert") else -1
    raw = {}
    for key in m.SCORES:
        edit = next((k for k in m.p.EDIT if key.startswith(k)), "")
        tag = key[len(edit) :]
        mask = int(tag) if tag.isdecimal() else 0
        delta = (
            11 * (mask & 1)
            + 3 * int(bool(mask & 2))
            + 2 * int(bool(mask & 4))
            + 4 * (mask & 3 == 3)
        )
        bias = -120 if edit == "zero" else 5
        outcome = bias - sign * scale * (delta if edit != "zero" else delta / 2)
        raw[key] = {k: np.full((96, 2), outcome) for k in ("lead", "diff")}
    return {name: raw}


@pytest.mark.parametrize("name", m.ARMS)
def test_order_background_and_clamp_do_not_change_orientation(name):
    row = m.contrasts(data(name), data(name, 0.25), name)

    def get(k):
        return row[name + "." + k + ".margin"][0]

    assert (get("value.lead.raw") == 11).all()
    assert (get("value.cue.negative") == 8.25).all()
    assert (get("joint.diff.raw") == 20).all()
    assert (get("rank.lead.rms.first") == 8).all()
    assert (get("rank.lead.gate.last") == 13).all()
    assert (get("both.lead.either") == 6).all()
    assert (get("weight.lead.left") == 5.5).all()


def test_mislabeled_weight_direction_is_rejected():
    d = {k: [1, 0] for k in m.p.EDIT}
    d["zero"][1] = -1
    d["double"][1] = 1
    m.parameters(d)
    d["left"][1] = 0.02
    with pytest.raises(ValueError, match="weight geometry"):
        m.parameters(d)


def test_recalculate_both_cohorts_and_reject_changes_in_replay():
    root = m.p.ROOT
    report = json.loads((root / "pivot-mixer.json").read_text())
    assert report == m.main() and report["tests"] == 1152
    assert set(report["cohorts"]) == {"fresh", "replay"}
    for v in report["cohorts"].values():
        assert len(v["cells"]) == 8
        for k, item in v["cells"].items():
            if k.endswith("last"):
                assert len(item["comparisons"]) == 136 and len(item["strict"]) == 8
                assert all(
                    not test["path"]
                    or (
                        test["geometry"]
                        and test["eligible"]
                        and test["rank"]
                        and test["value"]
                        and test["joint"]
                    )
                    for test in item["tests"].values()
                )
    row = json.loads((root / "pivot-395/mixer-0.json").read_text())["rows"][0]
    prior = json.loads((root / "pivot-394/detour-0.json").read_text())["rows"][0]
    m.validate(row, prior)
    row["1.restore"]["scores"]["7"]["letters"][0][0] += 2
    with pytest.raises(ValueError, match="endpoint replay"):
        m.validate(row, prior)
