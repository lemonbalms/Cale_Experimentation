import numpy as np
import pytest

from experiments.cale import pivot_hyssop_signal as signal


def test_reverse_cue_complements_masks_and_respects_offset():
    x = np.tile([0.0, 8, -2, 6, 0, 8, -2, 6], (3, 1))
    y = x[:, ::-1] - 6
    assert signal.complement(x, y) == 0
    y[0, 5] += 0.01
    with pytest.raises(ValueError, match="opposite"):
        signal.complement(x, y)


def test_signed_alignment_distinguishes_cancellation_and_missing_change():
    x = np.tile([0.0, 8, -2, 6, 0, 8, -2, 6], (3, 2, 1))
    report = signal.align(x)
    assert report["carry"]["put"] == 4 / 3 and report["attention"]["drop"] == -1 / 3
    assert report["interaction_rms_ratio"] == 0
    with pytest.raises(ValueError, match="constant"):
        signal.align(x * 0)
