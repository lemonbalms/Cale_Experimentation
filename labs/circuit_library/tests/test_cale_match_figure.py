"""The browser receives all signed values as exact bfloat16, including ties."""

import base64
import zlib

import numpy as np
import pytest

from experiments.cale import match_figure as f


def test_round_trip_preserves_bits_and_control_order():
    assert len(set(f.KEYS)) == 53 and set(f.KEYS) == set(f.p.KEYS)
    x = {
        key: np.array([[i, -i, i / 8, 0], [i, i, 1, 2]], dtype=float)
        for i, key in enumerate(f.KEYS)
    }
    bits = np.frombuffer(zlib.decompress(base64.b64decode(f.encode(x))), "u1")
    lo, hi = bits.reshape(2, 2, -1, 4).astype("u4")
    v = ((hi << 24) | (lo << 16)).view("f4")
    for i, key in enumerate(f.KEYS):
        np.testing.assert_array_equal(v[:, i], x[key])
    x["base"][0, 0] = 0.1
    with pytest.raises(ValueError, match="lossy score"):
        f.encode(x)


def test_every_donor_shares_query_but_only_single_swaps_change_truth():
    for group in f.p.COHORTS:
        rows = f.rows(group)
        assert len(rows) == 3072
        for i, row in enumerate(rows):
            assert int(row[0].split("-")[-2]) == (i >> 4 & 1)
            assert row[5] == (i >> 3 & 1)
            for mask in f.p.MASKS.values():
                y = rows[i ^ mask]
                assert (row[1], row[5]) == (y[1], y[5])
                assert (row[4] ^ y[4]) == int(mask in (1, 2))
