"""Raw provenance, mechanical equations, controls and the observed nulls."""

import copy

import pytest

from experiments.cale import pivot_conduit_report as r


@pytest.fixture(scope="module")
def dataset():
    return {k: r.read(r.p.ROOT, k) for k in ("conduit", "columns", "aligned")}


def test_head_means_and_raw_reports_match_the_archived_inputs(dataset):
    for k, (s, rows, hashes, weights, fit, _) in dataset.items():
        saved = r.p.preflight.read(r.p.ROOT / f"pivot-{k}.json")
        assert (
            hashes == saved["hashes"]
            and fit == saved["fit"]
            and weights == saved["layers"]
        )
        for idx, (tag, pairs) in enumerate(zip(s.GROUPS, s.samples()[1:], strict=True)):
            x, report = r.analyze(s, pairs, rows[idx * 96 : idx * 96 + 96], fit)
            panel = saved["cohorts"][tag]
            assert all(v == panel[j] for j, v in report.items())
            tests = r.terms(s, x)
            assert tests.keys() == panel["tests"].keys()
            for key, (arr, zero) in tests.items():
                assert (
                    zero == 0
                    and abs(float(arr.mean()) - panel["tests"][key]["mean"]) < 1e-8
                )
            assert (
                r.verdict(
                    s,
                    report["gate"],
                    report["geometry"],
                    report["mechanism"],
                    panel["tests"],
                )
                == panel["verdict"]
            )


def test_corruption_and_changed_causal_baseline_cannot_pass(dataset):
    s, rows, _, _, fit, _ = dataset["conduit"]
    changed = copy.deepcopy(fit)
    changed[2]["selection"]["heads"]["out"].reverse()
    with pytest.raises(ValueError, match="head selection"):
        r.selection(changed)
    changed = copy.deepcopy(fit)
    changed[2]["selection"]["columns"]["back"] = "0" * 64
    with pytest.raises(ValueError, match="matrix audit"):
        r.selection(changed)

    def replace(field):
        first = copy.deepcopy(rows[0][field])
        return first, [rows[0] | {field: first}, *rows[1:96]]

    values, block = replace("formula")
    values[0][0][2] += 1
    with pytest.raises(ValueError, match="formula consistency"):
        r.mechanism(s, block, fit)
    values, block = replace("controls")
    values[1][0][0][0][0] += 1
    with pytest.raises(ValueError, match="control rematch"):
        r.geometry(s, block, fit)
    t, raw, _, _, cal, _ = dataset["columns"]
    broken = copy.deepcopy(raw[0]["damage"])
    broken[t.I["back.open"]][1][1] = 1
    with pytest.raises(ValueError, match="weight restoration"):
        r.geometry(t, [raw[0] | {"damage": broken}, *raw[1:96]], cal)
    assert len(r.pairing(raw, rows)["path"]) == 15
    altered = copy.deepcopy(raw[0]["scores"])
    altered["values"][-1][0] += 1
    with pytest.raises(ValueError, match="comparison input"):
        r.pairing([raw[0] | {"scores": altered}, *raw[1:]], rows)


def test_peer_and_all_other_tests_are_required_even_with_favorable_selected_zeroing():
    s = r.p.Study("columns")
    panel = r.p.preflight.read(r.p.ROOT / "pivot-columns.json")["cohorts"]["334"]

    def verdict(values):
        return r.verdict(
            s, panel["gate"], panel["geometry"], panel["mechanism"], values
        )["oriented.margin"]

    tests = {k: {"pass": True} for k in panel["tests"]}
    assert verdict(tests)
    assert not verdict(tests | {"loss.other.1.margin": {"pass": False}})
    assert not verdict(panel["tests"])
