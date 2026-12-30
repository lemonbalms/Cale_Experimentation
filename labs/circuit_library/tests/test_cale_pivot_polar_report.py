import json

import numpy as np
import pytest

from experiments.cale import pivot_polar_report as r


def fixture(name, strength=1):
    # Independent effects, plus a large intercept for every change in reader.
    sign = -1 if name.endswith("insert") else 1
    rows = {k: 0 for k in r.SCORES}
    for host in (1, 4):
        for d in (2, 4):
            for size in (2, 4):
                rows[f"{host}.{d}{size}"] = (
                    sign * strength * ((d == 2) + 5 * (size == 2) + 10 * (host == 4))
                )
        for mask in range(8):
            for d in (0, 2, 4):
                key = r.baseline(host, mask, d)
                if key.count(".") != 2:
                    continue
                gain = (mask & 1) * (-2) + ((mask >> 1) & 1) * 3 + ((mask >> 2) & 1) * 9
                rows[key] = 40 * mask + sign * strength * (
                    (gain + 6 * (d == 2)) if d else 0
                )
    return {
        k: {field: np.full((96, 2), v) for field in ("lead", "diff")}
        for k, v in rows.items()
    }


@pytest.mark.parametrize("name", r.m.ARMS)
def test_natural_and_crossed_differences_identify_both_factors(name):
    values = r.contrasts(fixture(name), fixture(name, 0), name)

    def at(k):
        return values[name + "." + k + ".margin"][0]

    assert len(values) == 182
    assert (at("natural.4.lead") == 6).all()
    assert (at("larger_length.4.lead") == 4).all()
    assert (at("direction2.1.diff.4") == 1).all()
    assert (at("length.1.lead.2") == 5).all()
    assert (at("control.4.24.cue.raw") == 11).all()
    assert (at("equivalent.1.lead.2.upper") < 0).all()
    for slot in (1, 4):
        for source in (2, 4):
            for side in ("first", "last"):
                assert (at(f"reader.gate_{side}.up.{slot}.{source}.lead") == 9).all()
                assert (at(f"reader.rms_{side}.down.{slot}.{source}.lead") == 2).all()


def test_unidentified_and_mismatched_directions_are_withheld():
    stats = {"after": np.array([[4.0, 3.0, 0.5], [0.0, 1.0, 0.0]])}
    stats["before"] = stats["after"]
    for key in r.CROSS:
        stats[key] = (
            np.array([[3.0, 4.0, 1.0], [0.0, 0.0, 0.0]])
            if key.endswith("24")
            else np.array([[4.0, 3.0, 1.0], [0.0, 1.0, 0.0]])
        )
    assert all(not v["valid"] for v in r.matched(stats).values())
    stats = {k: v[:1] for k, v in stats.items()}
    assert all(v["valid"] for v in r.matched(stats).values())
    stats["4.24"][0, 0] = 3.2
    assert not r.matched(stats)["4.24"]["valid"]
    stats["4.24"][0, 1] = 5.0
    with pytest.raises(ValueError, match="requested direction"):
        r.matched(stats)


def test_recompute_both_directions_and_all_reader_baselines():
    root = r.p.ROOT
    report = json.loads((root / "pivot-polar.json").read_text())
    assert report == r.main() and report["tests"] == 2944
    for k, cell in report["cells"].items():
        if k.endswith("last"):
            assert len(cell["comparisons"]) == 728
            assert len(cell["strict"]) == 8
            for x in cell["tests"].values():
                if x["dominant"]:
                    assert (
                        x["control"]
                        and x["geometry"]
                        and x["matched"]
                        and x["eligible"]
                    )
    row = json.loads((root / "pivot-397/polar-0.json").read_text())["rows"][0]
    r.validate(row)
    row["1.restore"]["scores"].pop("4.1.0")
    with pytest.raises(ValueError, match="all arms"):
        r.validate(row)
