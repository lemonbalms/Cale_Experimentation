import json
from dataclasses import replace

import pytest

from experiments.cale import pivot_routeatom_identity as d


def sample(i):
    return d.Edit(i, "ko", "h3.6", 9, 22, 1.0, 2.0)


def test_repeating_a_stem_or_exposing_validation_cannot_create_an_entry():
    x = [sample(i) for i in range(7)]
    x.extend([sample(6)] * 6 + [sample(384), replace(sample(7), language="ko2")])
    assert not d.learn(x)[1]
    x.extend([sample(7), replace(sample(420), forward=99.0)])
    means, entries, _ = d.learn(x)
    assert means == {"h3.6": 1.0} and entries == {sample(0).key: 1.0}


def test_shared_slot_control_uses_exactly_the_same_scored_events():
    events = [sample(i) for i in range(768)]
    events.extend(replace(sample(i), removed=30, forward=-1.0) for i in range(384))
    events.extend(
        [
            replace(sample(410), removed=90, forward=12.0),
            replace(sample(459), language="en"),
        ]
    )
    means, entries, _ = d.learn(events)
    f = d.evaluate(events, means, entries, "ko", "forward")
    b = d.evaluate(events, means, entries, "ko", "reverse")
    assert f[:8] == [385, 384, 384, 96, 1.0, 1.0, 384, 0] and f[-1]
    assert b[4:6] == [0.75, 0.75] and b[-1]
    assert not d.evaluate(events, means, entries, "en", "forward")[-1]
    assert d.evaluate(events, means, entries, "ko2", "forward")[4] is None


def test_exploratory_korean_false_positives_are_ties_before_reconstruction():
    """Use saved vocabulary winners to locate errors without reclassifying ties."""
    if not (d.p.ROOT / "pivot-routeatom.json").exists():
        pytest.skip("requires private measurements")
    gaps = []
    for j in range(3):
        raw = json.loads((d.p.ROOT / f"pivot-816/chain-{j}.json").read_bytes())
        for i, row in enumerate(raw["rows"][1:37]):
            lang = d.p.PRIMARY[i % 9][0]
            if lang == "en":
                continue
            b = dict(zip(d.p.ARMS, row["scores"], strict=True))
            for start, x, y in zip(b["native"], b["15"], b["second.mix"], strict=True):
                if start[0] <= start[6]:
                    continue
                actual = x[3] if x[5] > x[6] else -1
                pred = y[3] if y[5] > y[6] else -1
                if actual != pred:
                    if pred == 32:
                        assert actual == -1 and x[5] == x[0] == x[9]
                    else:
                        assert pred == -1 and x[5] == x[0] and y[5] == y[0] == y[9]
                    gaps.append((lang, x[9] - x[0], y[9] - y[0]))
    assert sorted(gaps) == [
        ("ko", -0.125, 0.0),
        ("ko", 0.0, 0.125),
        ("ko2", 0.0, 0.125),
    ]


def test_joint_only_counterfactual_margins():
    """Post hoc check of the additive gold-minus-A margin, not vocabulary rank."""
    if not (d.p.ROOT / "pivot-routeatom.json").exists():
        pytest.skip("requires private measurements")
    predicted, residual = [], []
    for j in range(3):
        raw = json.loads((d.p.ROOT / f"pivot-816/chain-{j}.json").read_bytes())
        for i, row in enumerate(raw["rows"][1:37]):
            if d.p.PRIMARY[i % 9][0] == "en":
                continue
            arms = dict(zip(d.p.ARMS, row["scores"], strict=True))
            keys = ("native", "15", "high.h2", "high.h3", "high.p2")
            for start, x, u, v, w in zip(*(arms[k] for k in keys), strict=True):
                if not (
                    start[0] > start[6]
                    and x[3] == 32
                    and x[5] > x[6]
                    and u[0] <= u[6]
                    and v[0] <= v[6]
                    and w[0] > w[6]
                ):
                    continue
                base, h2, h3, both = (z[0] - z[9] for z in (x, u, v, w))
                predicted.append(h2 + h3 - base)
                residual.append(both - predicted[-1])
    assert (len(predicted), min(predicted), max(predicted)) == (6, 0.375, 1.25)
    assert (min(residual), max(residual), sum(v > 0 for v in residual)) == (0, 0.5, 5)


def test_all_raw_edits_match_the_report():
    f = d.p.ROOT / "pivot-routeatom.json"
    if not f.exists():
        pytest.skip("requires raw held-out interventions")
    doc = json.loads(f.read_bytes())
    events = d.read(d.p.ROOT, doc)
    assert d.tabulate(events) == (d.p.ROOT / "PIVOT_ROUTEATOM_IDENTITY.md").read_text()
    for lang in ("ko", "ko2"):
        if doc["results"][lang]["correct"][0] != 2304:
            continue
        slots = doc["results"][lang]["slots"]
        for k, row in slots.items():
            selected = [e for e in events if e.slot == k and e.language == lang]
            assert len(selected) == row["active"][0]
            for field, tag in (("forward", "one"), ("reverse", "omit")):
                assert sum(abs(getattr(e, field)) for e in selected) == pytest.approx(
                    row[tag]["shift"], rel=1e-9
                )
