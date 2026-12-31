"""Exercise the reader without distributing private measurements."""

import json

import pytest

from experiments.cale import pivot_littoral_view as view

p = view.p


def example():
    flags = {"reversal": True}
    means = {"wholeBefore": -1.0, "wholeAfter": 1.0, "whole": 2.0, "gate": 1.0}
    recoveries = {}
    for mode in p.MODES:
        for site in p.REGIONS:
            for prefix in ("", "path.", "peer."):
                flags[mode + "." + prefix + site] = True
            for edit in ("put", "back"):
                means[f"{mode}.{edit}.{site}"] = 2.0 if 63 in p.SITES[site] else -0.1
            recoveries[mode + "." + site] = {
                "lost": 1,
                "back": 1,
                "both": 0,
                "newLoss": 0,
            }
    for k in p.GROUPS:
        for v in p.GROUPS:
            means[f"map.{k}.{v}"] = 1.0
    events = {}
    for h in p.HEADS:
        events[p.arm(h, 1, 0, "all", "all")] = {"wins": 95, "lost": 1, "gained": 0}
    events["native"] = {"wins": 96, "lost": 0, "gained": 0}

    def totals(d):
        return {k: {name: z * 16 for name, z in t.items()} for k, t in d.items()}

    cell = {
        "verdict": flags,
        "means": means,
        "recovery": recoveries,
        "flips": {"flip": 90},
    }
    agg = {
        "verdict": {k: 16 for k in flags},
        "ci": {k: [x - 0.03, x, x + 0.03] for k, x in means.items()},
        "recovery": totals(recoveries),
        "flips": {"flip": 1440},
    }
    summary = {
        "eligible": 16,
        "paired": {"7.through": 1000, "6.through": 750, "shared": 700},
        "changed": {},
    }
    row = {"eligible": True}
    for stage in p.STAGES:
        row[stage] = {"6": cell, "7": cell, "events": events}
        summary[stage] = {"6": agg, "7": agg, "events": totals(events)}
    doc = {
        "rows": [dict(row, context=c) for c in range(3) for _ in range(16)],
        "summary": [summary] * 3,
        "spec": p.spec(),
        "hashes": {},
    }
    terms = [0.0] * 63 + [2.0]
    errors = {"observed": 2.0, "predicted": 2.0, "relative": 0.01}
    panel = {
        "whole": errors,
        "valueSingles": errors,
        "all": errors,
        "mass": [[1 / 64] * 64] * 4,
        "change": terms,
        "value": terms,
        "terms": terms,
        "effects": [[[0.0] * 40 + [2.0]] * 2] * 3,
        "alignment": {"matched": 0.01, "otherMedian": 1.2, "lower": 95},
    }
    transfer = {
        r: {
            "position": 63,
            "groups": [{"blocks": [[2.0, 2.0], [2.0, 2.0]], "aboveHalf": [8, 8]}] * 3,
        }
        for r in p.MODES
    }
    extra = {
        "plan": view.lab_plan.digest(view.b.PLAN),
        "hashes": {},
        "screens": [
            {"head": str(h), "stage": s, "panels": [panel] * 3, "transfer": transfer}
            for h in p.HEADS
            for s in view.b.READS
        ],
    }
    return doc, extra


def test_offline_view_withholds_mismatched_sources_and_means(monkeypatch):
    monkeypatch.setattr(p, "spec", dict)
    doc, extra = example()
    data = view.payload(doc, extra)
    assert len(data["screen"]) == 4 and data["positions"] == list(range(23, 64))
    assert "__DATA__" not in view.render(data)
    extra["hashes"] = {"trace": "different"}
    with pytest.raises(ValueError, match="binding"):
        view.payload(doc, extra)
    extra["hashes"] = {}
    doc["summary"][0]["live"]["7"]["ci"]["whole"][1] = 3
    with pytest.raises(ValueError, match="means"):
        view.payload(doc, extra)


def test_embedded_values_cannot_end_the_script():
    assert view.render({"v": "</script>"}).count("</script>") == 1


@pytest.mark.skipif(
    not (p.ROOT / "pivot-littoral.html").exists(), reason="generated offline report"
)
def test_both_derived_files_are_the_sources_of_the_rendered_view():
    inputs = [
        json.loads((p.ROOT / ("pivot-littoral" + s + ".json")).read_bytes())
        for s in ("", "-screen")
    ]
    assert (
        view.render(view.payload(*inputs))
        == (p.ROOT / "pivot-littoral.html").read_text()
    )
