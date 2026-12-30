"""Cross-check raw vocabulary winners independently of the report decoder."""

import json

import numpy as np
import pytest

from experiments.cale import pivot_split as p
from experiments.cale import pivot_split_report as r
from experiments.cale import pivot_split_view as view


def test_saved_page_contains_identical_lists_across_both_studies():
    page = (p.ROOT / "pivot-split.html").read_text()
    assert page == view.build()
    assert "<script src" not in page and "@@DATA@@" not in page
    data = json.loads(page.split('type="application/json">')[1].split("</script>")[0])
    assert set(data) == {"338", "339", "340", "341"}
    for a, b in (("338", "340"), ("339", "341")):
        assert data[a]["pairs"] == data[b]["pairs"]
    assert len({tuple(pair) for row in data.values() for pair in row["pairs"]}) == 192


def test_raw_strict_winners_and_ablated_effects_match_recorded_counts():
    saved = p.preflight.read(p.ROOT / "pivot-split.json")
    for key in p.GROUPS:
        s = p.Study(key)
        by_arm = (*s.ARMS, "natural")
        for panel, tag in enumerate(s.GROUPS):
            score = saved[key]["cohorts"][tag]["scores"]
            correct = np.zeros((17, 2, 2), int)
            transferred = np.zeros_like(correct)
            margins = np.zeros_like(correct, dtype=float)
            ties = np.zeros(17, int)
            for job in range(3):
                data = p.preflight.read(
                    p.ROOT / f"pivot-{s.GROUPS[0]}" / f"{key}-{job}.json"
                )
                for local, pair in enumerate(data["pairs"][panel]):
                    index = 32 * panel + local
                    assert pair == s.samples()[panel + 1][3 * local + job]
                    for j in range(17):
                        scores = (
                            data["scores"][index]["scores"]
                            if j < 16
                            else data["natural"][4 + index // 16]
                        )
                        for role in range(2):
                            word = pair[role]
                            other = pair[1 - role][-1]
                            for cue in (0, 1):
                                i = 4 * (j if j < 16 else index % 16) + role * 2 + cue
                                token = scores["top"][i][0]
                                highest, second = scores["values"][i]
                                chosen = (
                                    chr(token + 33)
                                    if 32 <= token < 58 and highest > second
                                    else None
                                )
                                letters = scores["letters"][i]
                                correct[j, role, cue] += int(chosen == word[3 * cue])
                                transferred[j, role, cue] += int(chosen == other)
                                margins[j, role, cue] += (
                                    letters[ord(other) - 65]
                                    - letters[ord(word[-1]) - 65]
                                )
                                ties[j] += int(highest == second)
            for j, k in enumerate(by_arm):
                assert correct[j].tolist() == score[k]["own"]
                assert transferred[j].tolist() == score[k]["donor"]
                assert np.array_equal(margins[j] / 96, score[k]["L"])
                assert int(ties[j]) == score[k]["ties"]
            if key == "split":
                delta = (
                    margins[s.I["other.open"]]
                    - margins[s.I["other.rest"]]
                    - (margins[s.I["off.open"]] - margins[s.I["off.rest"]])
                )
                for role in (0, 1):
                    t = saved[key]["cohorts"][tag]["tests"][f"contrast.{role}.margin"]
                    assert t["mean"] == pytest.approx(delta[role, 1] / 96, abs=1e-9)


def test_rotated_control_and_unmodified_exchange_are_audited():
    s = p.Study("exchange")
    rows, _, _, fit, _ = r.read(p.ROOT, "exchange")
    raw = rows[:96]
    a = raw[0]["controls"][1][0][0][0]
    a[0] += 1
    with pytest.raises(ValueError, match="turns|control"):
        r.geometry(s, raw, fit)
    raw[0]["reads"][-1][1][1][1][0][0] = 1
    with pytest.raises(ValueError, match="intact"):
        r.geometry(s, raw, fit)
