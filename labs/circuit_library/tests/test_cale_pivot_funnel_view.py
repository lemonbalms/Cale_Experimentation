"""Protect exact two-token comparisons and the offline reader."""

import json

import pytest

from experiments.cale import pivot_funnel_view as v


def example():
    margins = {
        k: [1.0, -1.0]
        for k in (*v.r.TRACK, "all", "allOff", "arithmetic", "source", "native")
    }
    return {
        "letters": "ABCDEF",
        "target": "A",
        "indices": [0, 0, 0, 0],
        "winners": {"native": [32, 33], "source": [33, 32]},
        "ties": {"native": [False] * 2, "source": [False] * 2},
        "exact": True,
        "competitor": 33,
        "nativeGap": margins,
        "highGap": margins.copy(),
    }


def test_identity_requires_same_untied_tokens():
    t = example()
    v.validate_case(t)
    t["ties"]["source"][0] = True
    with pytest.raises(ValueError, match="identity"):
        v.validate_case(t)
    t["ties"]["source"][0] = False
    t["winners"]["source"][0] = 35
    with pytest.raises(ValueError, match="identity"):
        v.validate_case(t)
    t["exact"] = False
    v.validate_case(t)


def test_original_target_cannot_be_its_own_competitor():
    t = example()
    t["competitor"] = 32
    with pytest.raises(ValueError, match="wrong token"):
        v.validate_case(t)


@pytest.mark.parametrize("unit", ["nativeGap", "highGap"])
def test_arithmetic_must_subtract_native_once(unit):
    t = example()
    t[unit]["arithmetic"] = [2.0, -2.0]
    with pytest.raises(ValueError, match="sum"):
        v.validate_case(t)


def test_untrusted_label_rejected():
    t = example()
    t["letters"] = "<img/>"
    with pytest.raises(ValueError, match="letters"):
        v.validate_case(t)


def test_page_is_reproducible():
    dest = v.p.ROOT / "pivot-funnel.html"
    if not dest.is_file():
        pytest.skip("private page absent")
    assert dest.read_text() == v.render(
        json.loads((v.p.ROOT / "pivot-funnel.json").read_bytes())
    )
