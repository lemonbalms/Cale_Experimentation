import json

import pytest

from experiments.cale import pivot_cedar as p


def test_replay_uses_both_endings_on_every_frame():
    assert json.loads((p.ROOT / "pivot-cedar-inputs.json").read_bytes()) == p.spec()
    assert len(set(p.IDS)) == 6
    for i in range(24):
        for j in range(3):
            s = p.signs(i, j)
            assert len(s) == 64 and s[::2] == [-x for x in s[1::2]]
            for k in range(64):
                word = p.pairs()[i // 8 * 96 + j + 3 * (k // 2)][k % 2]
                assert word[-1] == p.PANELS[i // 8][int(s[k] < 0)]


def test_le_encoding_and_restricted_swap():
    torch = pytest.importorskip("torch")
    import base64

    import numpy as np

    from experiments.cale import pivot_cedar_gpu as m

    z = torch.arange(64 * 2048).reshape(64, 2048).bfloat16()
    raw = m.encode(z)[0]
    assert np.array_equal(
        np.frombuffer(base64.b64decode(raw), "<i2"), z.view(torch.int16).numpy().ravel()
    )
    x = torch.arange(32).reshape(8, 4).bfloat16()
    v = m.step(x, torch.eye(4, dtype=torch.float64)[0])[0]
    assert v["core"][:, 0].equal(v[p.FULL][:, 0]) and v["core"][:, 1:].equal(x[:, 1:])
