import json

import pytest

from experiments.cale import pivot_quill as p


def test_prior_stems_are_excluded_and_each_instruction_gets_the_same_held_out_lists():
    assert p.spec() == json.loads((p.ROOT / "pivot-quill-inputs.json").read_text())
    seen, used = p.history()
    for i, g in enumerate(p.panels()):
        assert len(g) == 96
        for q in g:
            stem = frozenset(q[0][:4])
            assert stem not in seen and len({w[:4] for w in q}) == 1
            assert sorted(w[-1] for w in q) == list(p.FAMILIES[i // 2])
            seen.add(stem)
            for w in q:
                assert frozenset(w) not in used and len(set(w)) == 5
                used.add(frozenset(w))
    for j in range(3):
        layout = p.layout(j)
        assert len(layout) == 30 and all(len(b["words"]) == 64 for b in layout)
        assert layout[:6] == p.layout(0)[:6]
        for i, g in enumerate(p.panels()):
            for f in p.FRAMES:
                assert [
                    w
                    for b in layout
                    if b["frame"] == f and b["group"] == i
                    for w in b["words"]
                ] == [w for q in g[j::3] for w in q]
    with pytest.raises(ValueError):
        p.layout(3)


def test_token_misalignment_is_rejected():
    class Dummy:
        def apply_chat_template(self, *args, **kwargs):
            return [0] * 64

    with pytest.raises(ValueError, match="template"):
        p.encode(Dummy(), p.layout(0))
