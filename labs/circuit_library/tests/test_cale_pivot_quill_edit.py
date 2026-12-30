import pytest

from experiments.cale import pivot_quill_edit as p


def test_same_size_columns_without_replacement_and_disjoint_from_top64():
    scores = list(range(512))
    norms = [(j % 8) + 1 for j in scores]
    top, ctrl = p.choose(scores, norms)
    assert top == list(range(511, 495, -1))
    assert len(set(ctrl)) == 16 and max(ctrl) < 448
    assert [norms[k] for k in ctrl] == [norms[k] for k in top]
    assert p.choose([1] * 512, [1] * 512) == (list(range(16)), list(range(64, 80)))
    with pytest.raises(ValueError):
        p.choose(scores[:511], norms)
    assert len(p.ARMS) == len(set(p.ARMS)) == 46
