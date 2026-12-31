"""Keep ties and new donor errors separate from switches to the designated rival."""

import numpy as np
import pytest

from experiments.cale import pivot_parity_losses as audit


def test_rival_switch_and_joint_lead_are_distinct():
    # Only column pairs 0:2 and 4:6 are needed after the trace has been verified.
    good = [5, 4, 0, 1, 5, 4]
    rival = [4, 5, 1, 0, 5, 4]
    other = [4, 3, 2, 0, 5, 4]
    tied = [5, 5, 1, 0, 5, 5]
    missing = [4, 5, 1, 2, 5, 5]
    original = np.array([good] * 5 + [tied])
    changed = np.array([rival, other, tied, missing, good, rival])
    donor = np.array([good, good, rival, good, other, good])
    assert audit.classify(original, changed, donor) == {
        "rival": 1,
        "other": 1,
        "targetTied": 1,
        "othersTied": 1,
        "lost": 4,
        "runnerWon": 1,
        "lostNear": 4,
        "winsNear": 5,
        "back": 3,
        "rivalBack": 1,
        "newLoss": 1,
    }


@pytest.mark.skipif(
    not (audit.p.ROOT / "pivot-parity.json").exists(), reason="private trace"
)
def test_all_lost_wins_reconcile_with_the_independent_repair_counts():
    data = audit.run()
    assert set(data) == set(audit.p.PANELS)
    for heads in data.values():
        for edits in heads.values():
            for cells in edits.values():
                assert len(cells["words"]) == 2
                r = cells["total"]
                assert r["runnerWon"] <= r["rival"] + r["other"]
                assert r["lostNear"] <= min(r["lost"], r["winsNear"])
                assert r["rivalBack"] <= min(r["back"], r["rival"])
