"""Descriptive post hoc overlaps on the same trials. No extra hypothesis tests."""

import json

import numpy as np
from test_cale_pivot_maple_audit import Reader, p


def recoveries():
    raw = [
        json.loads((p.ROOT / f"pivot-445/maple-{j}.json").read_bytes())
        for j in range(3)
    ]
    out = {}
    for start, tag in ((9, "AC"), (17, "AC_BD"), (1, "BD")):
        all_counts = []
        for i in range(start, start + 8, 2):
            rd = Reader(raw, i)

            def flag(k, rd=rd):
                return rd.arm("core", k)[1, :, 1].astype(bool)

            at_risk = rd.arm("core", "drop")[2, :, 1].astype(bool)
            s, m = flag("sign"), flag("size")
            opened = flag("base")
            direct = rd.message("core", 1)[1, :, 1].astype(bool)
            via = rd.message("core", 30)[1, :, 1].astype(bool)
            # Counts among original Y wins that now choose X with the channel clamped.
            # Base, sign, size, their overlap, natural response and its overlaps,
            # then direct and indirect paths, alone and intersected with recovery.
            bits = [
                np.ones_like(s),
                s,
                m,
                s & m,
                opened,
                opened & s,
                opened & m,
                direct,
                via,
                opened & direct,
                opened & via,
                opened & ~direct & ~via,
                opened & direct & via,
            ]
            row = [int((at_risk & z).sum()) for z in bits]
            # For each calibrated target require Y to win before removal on both paths.
            for target in ("1.5", "3.0"):
                states = [
                    [rd.margin("core", target, h, "match", j) for j in (0, 1)]
                    for h in ("held", "live")
                ]
                common = (states[0][0][1, :, 1] * states[1][0][1, :, 1]).astype(bool)
                row.extend(
                    (
                        int(common.sum()),
                        *(
                            int((common & post[2, :, 1].astype(bool)).sum())
                            for _, post in states
                        ),
                    )
                )
            all_counts.append(row)
        out[tag] = np.sum(all_counts, axis=0).tolist()
    return out


def test_same_prompt_overlap_and_common_pre_drop_winners():
    assert recoveries() == {
        "AC": [
            83,
            75,
            52,
            51,
            71,
            69,
            52,
            62,
            11,
            62,
            11,
            9,
            11,
            347,
            204,
            244,
            357,
            0,
            1,
        ],
        "AC_BD": [
            67,
            58,
            37,
            37,
            55,
            55,
            37,
            51,
            5,
            51,
            5,
            4,
            5,
            339,
            170,
            221,
            346,
            0,
            0,
        ],
        "BD": [201, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 377, 0, 0, 379, 0, 0],
    }
