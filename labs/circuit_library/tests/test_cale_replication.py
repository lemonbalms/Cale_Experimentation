"""Check independent prompts, fixed budgets, provenance and two-way inference."""

import json
import re

import numpy as np
import pytest

from experiments.cale import lab_plan as lab
from experiments.cale import replication as rep
from experiments.cale import replication_report as report


def test_new_panel_is_disjoint_with_four_balanced_letters_per_domain():
    panel = rep.panel()
    assert len(panel) == len({r["id"] for r in panel}) == 1000
    assert not {r["question"] for r in panel}.intersection(
        r["question"] for r in lab.generate()
    )
    assert len(rep.DRAWS) == len(set(rep.DRAWS)) == 30
    assert rep.REFERENCE not in rep.DRAWS
    assert len(rep.NAMES) == 34
    for g in lab.DOMAINS:
        rows = [r for r in panel if r["group"] == g]
        assert [sum(r["gold"] == i for r in rows) for i in range(4)] == [50] * 4


def test_all_keys_are_independently_recoverable():
    panel = rep.panel()
    for r in panel:
        q, g = r["question"], r["group"]
        numbers = list(map(int, re.findall(r"\d+", q)))
        if g == "math":
            a, b, c, *m = numbers
            value = str((a * b + c) % m[0] if m else a + b - c)
        elif g == "capital":
            places = rep.facts(rep.COUNTRIES if r["scope"] == "country" else rep.STATES)
            if r["family"] == "forward":
                value = dict(places)[q.split("capital of ")[-1][:-1]]
            else:
                value = {b: a for a, b in places}[
                    q.split(" has ")[-1].split(" as its")[0]
                ]
        elif g == "sort":
            value = ", ".join(str(x) for x in sorted(numbers))
        elif g == "logic":
            pairs = re.findall(r"(\w+) is taller than (\w+)", q)
            higher = dict(pairs)
            (name,) = set(higher) - set(higher.values())
            ordered = [name]
            for _ in range(3):
                ordered.append(higher[ordered[-1]])
            value = ordered[
                ["tallest", "second tallest", "second shortest", "shortest"].index(
                    r["family"]
                )
            ]
        else:
            vals = numbers[:5]
            value = str(
                vals[5 - numbers[-1] if r["family"] == "index" else 4 - numbers[-1]]
            )
        assert r["options"][r["gold"]] == value


def test_geography_pairs_do_not_reuse_old_facts_and_resample_together():
    rows = rep.panel()
    clusters = report.clusters(rows)
    assert sum(map(len, clusters.values())) == 900
    for key, reference in (("country", rep.COUNTRIES), ("state", rep.STATES)):
        observed = set()
        for a, b in clusters[key]:
            fwd, rev = rows[a], rows[b]
            assert fwd["family"] == "forward" and rev["family"] == "reverse"
            observed.add((rev["options"][rev["gold"]], fwd["options"][fwd["gold"]]))
        assert len(observed) == 50
        assert observed == set(rep.facts(reference))
        assert not observed.intersection(lab.PLACES)


def test_seed_draws_cannot_reassign_budget_between_experts(monkeypatch):
    parent = np.ones((2, 2, 16), bool)
    ref = parent.copy()
    ref[:, :, 8:] = False
    trial = {"packed": parent, "math": ref, "previous": lab.scramble(ref, parent, 702)}
    monkeypatch.setattr(rep, "NAMES", ("original", *trial))
    monkeypatch.setattr(rep.protocol, "SHAPE", parent.shape)
    monkeypatch.setattr(rep, "PARENT_COUNT", int(parent.sum()))
    monkeypatch.setattr(rep, "MASK_COUNT", int(ref.sum()))
    assert len(rep.validate(trial)) == 3
    with pytest.raises(ValueError, match="duplicate"):
        rep.validate(trial | {"previous": ref.copy()})
    off = ref.copy()
    off[0, 0, 0] = False
    off[0, 1, -1] = True
    assert off.sum() == ref.sum()
    with pytest.raises(ValueError, match="budget"):
        rep.validate(trial | {"previous": off})


def test_controls_never_contribute_to_the_30_draw_mean():
    rows = rep.panel()
    yes = "".join(lab.LETTERS[r["gold"]] for r in rows)
    no = "".join(lab.LETTERS[(r["gold"] + 1) % 4] for r in rows)
    labels = {k: (yes if k in rep.NAMES[:4] else no) for k in rep.NAMES}
    s = report.analyze(rows, labels)
    assert s["mean_accuracy_pct"]["ci95"] == [0, 0]
    assert s["mean_minus_control_pp"]["original"]["ci95"] == [-100, -100]
    assert not s["noninferior_to_original"]
    assert s["stability"]["all_wrong"] == 1000
    assert s["stability"]["mean_pairwise_agreement_pct"] == 100


def test_bootstrap_samples_whole_masks_and_keeps_the_controls_paired():
    groups = report.clusters(rep.panel())
    correct = np.ones((34, 1000), dtype=np.int32)
    correct[4:19] = 0
    fresh, base, effects = report.bootstrap(correct, groups)
    assert (base == 1000).all()
    assert 490 < fresh.mean() < 510
    assert fresh.std() > 75
    assert np.allclose(effects["capital"], effects["state"] + effects["country"])
    assert np.allclose(effects["math"] * 5, fresh - 1000)
    assert np.allclose(fresh * 30 / 1000, (fresh * 30 / 1000).round())
    correct[:] = np.arange(1000) % 3 == 0
    paired, base, null = report.bootstrap(correct, groups)
    assert all((v == 0).all() for v in null.values())
    assert paired.std() > 0 and np.all(paired == base[:, 0])


def test_shard_must_match_prior_plan_and_cannot_change_batch_order(tmp_path):
    rows = [{"id": str(i)} for i in range(6)]

    def part(name, ids, signature=report.TRIAL):
        return {
            "shard": 0,
            "plan": signature,
            "scores": {name: {k: [1, 2, 3, 4] for k in ids}},
            "batches": [ids],
            "seconds": 1,
            "peak": 12,
        }

    first = tmp_path / "part-0-0.json"
    second = tmp_path / "part-0-1.json"
    first.write_text(json.dumps(part("original", ["0", "3"], "changed")))
    with pytest.raises(ValueError, match="wrong plan"):
        report.merge(tmp_path, rows)
    first.write_text(json.dumps(part("original", ["0", "3"])))
    second.write_text(json.dumps(part("math", ["3", "0"])))
    with pytest.raises(ValueError, match="inconsistent batches"):
        report.merge(tmp_path, rows)
    second.write_text(json.dumps(part("original", ["0", "3"])))
    with pytest.raises(ValueError, match="duplicate"):
        report.merge(tmp_path, rows)


def test_no_missing_condition_can_be_silently_dropped():
    with pytest.raises(ValueError, match="wrong arms"):
        report.analyze(rep.panel(), {"previous": "A" * 1000})


def test_figure_includes_every_seed_once_and_keeps_ties_visible():
    import xml.etree.ElementTree as xml

    from experiments.cale import replication_figure as fig

    stats = {
        "scores": {k: {"total": 701} for k in rep.NAMES},
        "mean_accuracy_pct": {"estimate": 70.1, "ci95": [68.9, 71.6]},
    }
    svg = xml.fromstring(fig.render({"analysis": stats}, ko=True))
    dots = svg.findall(".//{*}circle[@class='draw']")
    assert len(dots) == 30
    assert len({e.get("cx") for e in dots}) == 1
    assert len({e.get("cy") for e in dots}) == 30
    assert {int(e[0].text.split()[0]) for e in dots} == set(rep.DRAWS)


def test_inclusive_point_threshold_does_not_override_strict_interval(monkeypatch):
    rows = rep.panel()
    yes = "".join(lab.LETTERS[r["gold"]] for r in rows)
    labels = dict.fromkeys(rep.NAMES, yes)

    def tied_at_boundary(correct, groups):
        return np.full(10, 980), np.full((10, 4), 1000), {}

    monkeypatch.setattr(report, "bootstrap", tied_at_boundary)
    assert not report.analyze(rows, labels)["noninferior_to_original"]


def test_partial_conditions_merge_only_with_identical_question_membership(tmp_path):
    rows = [{"id": str(i)} for i in range(6)]
    for j in range(3):
        for k, arms in enumerate([rep.NAMES[:4], rep.NAMES[4:]]):
            batch = [str(j), str(j + 3)]
            payload = {
                "shard": j,
                "plan": report.TRIAL,
                "scores": {name: {i: [0, 1, 2, 3] for i in batch} for name in arms},
                "batches": [batch],
                "seconds": k + 1,
                "peak": 12,
            }
            target = tmp_path / f"part-{j}-{k}.json"
            target.write_text(json.dumps(payload))
    merged, detail = report.merge(tmp_path, rows)
    assert all(d["items"] == 2 and d["seconds"] == 2 for d in detail)
    assert all(v == dict.fromkeys(map(str, range(6)), 3) for v in merged.values())
    del payload["scores"][rep.NAMES[-1]][batch[0]]
    target.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="incomplete"):
        report.merge(tmp_path, rows)
