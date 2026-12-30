"""Post hoc same-item overlap of the two leading streams and response under C edits."""

import json

import numpy as np
from test_cale_pivot_aspen_audit import Trials, p, winners


def compare():
    raw = [
        json.loads((p.ROOT / f"pivot-449/aspen-{j}.json").read_bytes())
        for j in range(3)
    ]
    out = {}
    for tag, start in (("AC", 9), ("AC_BD", 17)):
        rows = []
        for i in range(start, start + 8, 2):
            trial = Trials(raw, i)
            masks = trial.grid("natural", "full")
            pred = winners(masks)[:, :, 1]
            eligible = trial.ok[:, 1] & (pred[0] == 32)
            back = pred == 34
            direct = back[15]
            two = back[9]
            live = winners(trial.arm("core", "base"))[:, 1] == 34

            def before(q, trial=trial):
                return winners(trial.decoder("native", q))[:, 1] == 34

            def after(q, trial=trial):
                return winners(trial.decoder("base", q))[:, 1] == 34

            # Risk, single, paired, complement, direct/live; intersections;
            # same live recoveries under each readout edit, then clean retention.
            sets = [
                np.ones_like(direct),
                back[1],
                back[8],
                two,
                back[6],
                direct,
                live,
                two & direct,
                two & live,
                direct & live,
                back[1] & back[8],
                two & ~back[1] & ~back[8],
                live & after("C"),
                live & after("A"),
                live & after("plus"),
                live & after("minus"),
            ]
            rows.append(
                [int((eligible & flag).sum()) for flag in sets]
                + [
                    int((trial.ok[:, 1] & before(q)).sum())
                    for q in ("A", "C", "plus", "minus")
                ]
            )
        out[tag] = np.sum(rows, axis=0).tolist()
    return out


def test_stream_overlap_and_lost_clean_C_wins():
    assert compare() == {
        "AC": [
            68,
            30,
            24,
            50,
            0,
            51,
            56,
            49,
            50,
            51,
            24,
            20,
            0,
            56,
            53,
            50,
            373,
            204,
            372,
            373,
        ],
        "AC_BD": [
            72,
            22,
            21,
            48,
            0,
            48,
            52,
            48,
            48,
            48,
            21,
            26,
            0,
            52,
            49,
            50,
            379,
            235,
            379,
            379,
        ],
    }
