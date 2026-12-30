"""Descriptive, post-hoc transitions with layer 39 live and only MLP38 changed."""

import json

import numpy as np
from test_cale_pivot_elm_audit import read, sources

from experiments.cale import pivot_elm as p


def test_same_prompts_recover_c_when_mlp38_reopens():
    raw = [
        json.loads((p.ROOT / f"pivot-430/elm-{j}.json").read_bytes()) for j in range(3)
    ]
    # C -> A under mask 6, followed by A/C/tie/third under 7, then new C -> A.
    expected = {
        (8, "core"): (150, 15, 134, 1, 0, 0),
        (16, "core"): (123, 16, 103, 4, 0, 1),
        (8, "36"): (149, 41, 101, 5, 2, 0),
        (16, "36"): (145, 49, 96, 0, 0, 0),
    }
    for (base, key), values in expected.items():
        rows = [[list(sources(raw, i + base, 1))] for i in range(1, 8, 2)]
        before, after = [
            np.concatenate([read(row, key, m)[:, 0] for row in rows], axis=1)
            for m in (6, 7)
        ]
        switched = before[1].astype(bool)
        assert switched.shape == (384,)
        partition = after[:, switched].sum(1)
        assert values == (
            switched.sum(),
            partition[1],
            partition[3],
            partition[4],
            partition[5] + partition[6],
            after[1, ~switched].sum(),
        )
        assert values[0] == sum(values[1:5])
