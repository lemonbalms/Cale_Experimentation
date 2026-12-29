import numpy as np
import pytest

from experiments.cale import pivot_message_report as r

p = r.p


def test_one_bad_direction_or_geometry_blocks_corresponding_claim():
    axis = {"sha256": "a" * 64, "norm": 1.0, "bytes": 7256}
    r.verify([axis] * 3)
    with pytest.raises(ValueError, match="axis identity"):
        r.verify([axis, axis, axis | {"sha256": "0" * 64}])
    m = np.ones((96, 3, 2, 2, 3))
    m[..., 2] = 0
    m[4, 1, 0, 0, 1] = 1.2
    a = r.geometry([{"controls": row, "alignment": np.ones((2, 3))} for row in m])
    assert a[0]["one"]["failed"] == [4] and a[1]["one"]["pass"]
    x = {k: {m: np.zeros((96, 2)) for m in p.timing.METRICS.values()} for k in p.ARMS}
    tests = {k: {"pass": True} for k in p.terms({"A": x, "B": x})}
    tests["A.anchor.late.1.margin"]["pass"] = False
    d = r.verdict({l: {"pass": True} for l in "AB"}, tests, {"A": a, "B": a})
    assert not d["A.clean.one.0"] and d["A.clean.two.0"]
    assert not d["A.fixed.1"] and d["A.clean.one.1"] and d["B.fixed.1"]


def test_unfiltered_intersections_and_signed_alignment_match_raw():
    report = p.preflight.read(p.ROOT / "pivot-message.json")
    assert report == r.main()
    raw = [
        p.preflight.read(p.ROOT / "pivot-280" / f"message-{i}.json") for i in range(3)
    ]
    for i, w in enumerate(p.panels()):
        group = report["cohorts"][str(280 + i)]
        for j, l in enumerate("AB"):
            for t in (0, 1):
                joint = split = fixed = 0
                vals = []
                for n, word in enumerate(w):
                    ix = i * 64 + j * 32 + n // 3
                    row = raw[n % 3]["scores"][ix]
                    vals.append(raw[n % 3]["angles"][ix]["alignment"][t][1])
                    c = []
                    for b in range(32):
                        a, z = row["values"][2 * b + t]
                        target = ord(word[(t if b == 0 else 1 - t) * 3]) - 33
                        c.append(a > z and row["top"][2 * b + t][0] == target)
                    assert c[8] == c[11]
                    live = c[0] and not c[5] and c[8] and c[9] and not c[10]
                    transfer = c[0] and not c[5] and c[12] and not any(c[13:16])
                    joint += live and transfer
                    split += live
                    fixed += transfer
                z = group["joint"][l][t]
                assert z["both"] == joint and z["parallel_without_residual"] == split
                assert z["fixed_without_controls"] == fixed
                assert group["angles"][l][t]["median_signed_cosine"] == pytest.approx(
                    np.median(vals)
                )
