"""A two-position prediction must use the same examples in each sum."""

import numpy as np
import pytest

from experiments.cale import pivot_littoral_lines as lines


def test_equal_means_do_not_reproduce_individual_examples():
    v = np.zeros((2, 41))
    v[0, 58 - 23] = 3
    v[1, 61 - 23] = 1
    v[0, 34 - 23] = 1
    v[1, 38 - 23] = 3
    x = lines.describe(v, np.array([3.0, 1.0]))
    assert x["late"]["relative"] == 0
    assert x["late"]["predicted"] == x["early"]["predicted"] == 2
    assert x["early"]["mae"] == 2 and x["markers"]["relative"] == 1


def test_all_frames_must_have_the_same_four_lines(monkeypatch):
    from types import SimpleNamespace

    task = lines.p.last.caraway.prompts.prev.prev.prev.p.task
    seq = [198 if i in lines.LINES else 0 for i in range(64)]
    monkeypatch.setattr(task, "encode", lambda *_: [seq])
    tok = SimpleNamespace(decode=lambda ids: "\n")
    lines.verify_tokens(tok)
    seq[38] = 0
    with pytest.raises(ValueError, match="line positions"):
        lines.verify_tokens(tok)
