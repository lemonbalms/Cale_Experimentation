import numpy as np
import pytest

from experiments.cale import pivot_block_report as r

p = r.p


def test_angle_gates_reject_one_bad_site_even_if_averages_look_good():
    a = np.ones((96, 2, 2, 2, 3))
    a[..., 2] = 0
    assert all(v["pass"] for v in r.geometry(a).values())
    a[8, 1, 0, 1, 1] = 1.04
    a[5, 0, 1, 1, 2] = 0.03
    a[6, 0, 1, :, 0] = 0
    z = r.geometry(a)
    assert z["add.1"]["failed_rows"] == [5, 6] and z["add.1"]["zero"] == 1
    assert z["cut.0"]["failed_rows"] == [8]
    assert z["add.0"]["pass"] and z["cut.1"]["pass"]
    with pytest.raises(ValueError, match="geometry"):
        r.geometry(a[:-1])


def test_block_score_replay_and_paired_original_losses():
    report = p.preflight.read(p.ROOT / "pivot-block.json")
    assert report == r.main()
    raw = [p.preflight.read(p.ROOT / "pivot-276" / f"block-{i}.json") for i in range(3)]
    for i, (words, g) in enumerate(zip(p.panels(), p.GROUPS, strict=True)):
        panel = report["cohorts"][g]
        for j, label in enumerate(("A", "B")):
            for t in range(2):
                rows = [
                    raw[l % 3]["scores"][64 * i + 32 * j + l // 3] for l in range(96)
                ]
                diff = 0
                for bg, before, after in (
                    ("clean", 0, 8),
                    ("post19", 5, 14),
                    ("post27", 7, 20),
                ):
                    gained = lost = 0
                    for word, row in zip(words, rows, strict=True):
                        target = ord(word[t * 3 if bg == "clean" else (1 - t) * 3]) - 33
                        hit = []
                        for arm in (before, after, after + 1):
                            top = row["top"][2 * arm + t][0]
                            a, b = row["values"][2 * arm + t]
                            hit.append(int(a > b and top == target))
                        assert hit[0] == hit[2]
                        gained += hit[1] > hit[0]
                        lost += hit[1] < hit[0]
                    rec = panel["transitions"][label][bg + ".zero"]
                    assert (gained, lost) == (rec["gained"][t], rec["lost"][t])
                    if bg != "post19":
                        diff += (lost - gained) * (-1 if bg == "clean" else 1)
                assert panel["tests"][f"{label}.active.specific.{t}.wins"][
                    "mean"
                ] == pytest.approx(diff / 96, abs=1e-8)
