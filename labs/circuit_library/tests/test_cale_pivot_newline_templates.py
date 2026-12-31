"""Every template edge must isolate the named token positions in both cues."""

import pytest

from experiments.cale import pivot_newline_templates as a


def test_both_extremes_and_one_step_neighbors_are_distinct():
    assert len(set(a.PROBES)) == 16
    assert all(min(n.bit_count(), 7 - n.bit_count()) <= 1 for n in a.PROBES)
    assert len({a.frame(n) for n in range(128)}) == 128
    assert a.frame(0) == a.p.FRAMES[0] and a.frame(127) == a.p.FRAMES[1]


def test_reject_side_effect_on_other_tokens():
    masks = {a.frame(i): i for i in range(128)}
    leak = False

    def encode(text):
        n = masks[text]
        left = [0] * 64
        for i, (sites, *_) in enumerate(a.SLOTS):
            for s in sites:
                left[s] = (n >> i) & 1
        left[40:56:3] = [ord(c) - 33 for c in "ABCDEF"]
        for j in (34, 38, 58, 61):
            left[j] = 198
        left[56] = int(leak and n == 72)
        right = left.copy()
        right[23] = 1
        return left, right

    assert a.audit(encode)["pairedChecks"] == 896
    leak = True
    with pytest.raises(ValueError, match="wording alignment"):
        a.audit(encode)
