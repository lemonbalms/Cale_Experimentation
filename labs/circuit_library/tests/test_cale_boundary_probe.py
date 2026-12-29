import json

import pytest

from experiments.cale import boundary_probe as b


def layout():
    opts = {letter: [[5, i], [6, 10 + i]] for i, letter in enumerate("ABCD")}
    labels = "CADB"
    ids = [88] * 95
    for k, letter in zip(b.LABELS, labels, strict=True):
        ids[k - 1 : k + 1] = opts[letter][0]
    return ids, labels, opts


def test_16_encodings_vary_only_selected_boundaries():
    ids, labels, opts = layout()
    original = ids.copy()
    seen = set()
    for mask in range(16):
        result = b.change(ids, labels, opts, mask)
        seen.add(tuple(result))
        assert ids == original
        assert result[-18:] == original[-18:]
        assert (
            sum(a != c for a, c in zip(original, result, strict=True))
            == 2 * mask.bit_count()
        )
        for i, k in enumerate(b.LABELS):
            assert result[k - 1 : k + 1] == opts[labels[i]][(mask >> i) & 1]
    assert len(seen) == 16


def test_refuse_invalid_labels_ids_and_lengths_even_for_unedited_prompt():
    ids, letters, opts = layout()
    for seq, labels, mask in [
        (ids, letters, 16),
        (ids, "ABCD", 0),
        (ids[1:], letters, 1),
        (ids, "AAAA", 0),
    ]:
        with pytest.raises(ValueError):
            b.change(seq, labels, opts, mask)
    ids[b.LABELS[-1] - 1] = 44
    with pytest.raises(ValueError, match="canonical"):
        b.change(ids, letters, opts, 1)


def test_calibration_artifact_uses_the_pinned_tokenizer_and_complete_cross():
    result = json.loads((b.p.ROOT / "boundary-probe.json").read_bytes())
    assert result["revision"] == b.preflight.REVISION
    assert result["seed"] == b.SEED
    assert result["positions"] == list(b.LABELS)
    assert result["frames"] == 48 * 2 * 24
    assert result["unique_per_frame"] == result["masks"] == 16
    assert result["equal_text_and_length"] == 16 * result["frames"]
    assert result["tokens_per_frame"] == 95
    table = result["canonical_and_fused_ids"]
    assert set(table) == set("ABCD")
    ids = [0] * 95
    for k, letter in zip(b.LABELS, "ABCD", strict=True):
        ids[k - 1 : k + 1] = table[letter][0]
    assert len({tuple(b.change(ids, "ABCD", table, m)) for m in range(16)}) == 16
