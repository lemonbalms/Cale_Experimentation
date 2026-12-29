"""Recreate every retained contrast, gate, comparison, projection and display."""

import json
from statistics import mean

import pytest

from experiments.cale import trio_data as data
from experiments.cale import trio_figure as figure
from experiments.cale import trio_plan as p
from experiments.cale import trio_report as report
from experiments.cale import trio_scan as scan


def test_context_signs_and_conditional_key_effect_match_each_raw_list():
    # Independent check of the high-minus-low sign, including reversed imports.
    results = json.loads((p.ROOT / "trio-context.json").read_text())["groups"]
    for group, suffix in [("237", "ab"), ("238", "cd")]:
        rows = []
        for letter in suffix:
            panel = [None] * 48
            for j in range(3):
                file = p.ROOT / f"trio-240{letter}" / f"context-{j}.json"
                batch = json.loads(file.read_text())
                assert batch["blocks"] == list(range(j, 48, 3))
                panel[j::3] = batch["scores"]
            rows.extend(panel)

        def effects(high, low, samples=rows):
            margins = []
            changes = []
            for i, row in enumerate(samples):
                target = (1, 2, 3, 2, 3, 3)[i % 6]  # AB AC AD BC BD CD
                a, b = row[high], row[low]
                rivals = set(range(4)) - {target}
                ha = a[target] - max(a[j] for j in rivals)
                lb = b[target] - max(b[j] for j in rivals)
                margins.append(ha - lb)
                changes.append(int(ha > 0) - int(lb > 0))
            return {
                "net": sum(changes),
                "margin": round(mean(margins), 8),
                "positive": changes.count(1),
                "negative": changes.count(-1),
                "unchanged": changes.count(0),
            }

        for way in ("pass", "cut"):
            for earlier, entry in results[group][way]["pairs"].items():
                base = f"{way}.{earlier}."
                for site, observed in entry["sites"].items():
                    args = (base + site, base + "base")
                    assert observed == effects(*(args if way == "pass" else args[::-1]))
                code = "".join(
                    "b" if (bit == "1") == (way == "pass") else "0" for bit in earlier
                )
                pre = f"{way}.read.{code}"
                for role, observed in entry["projection"].items():
                    hi, lo = ("b", "v") if role == "k_after_v" else (role, "0")
                    if way == "cut":
                        hi, lo = lo, hi
                    assert observed == effects(pre + hi, pre + lo)


def test_every_contrast_and_display_replays():
    r = report.main(p.ROOT)
    assert r == p.preflight.read(p.ROOT / "trio-report.json")
    assert len(r["hashes"]) == 12
    for summary in r["groups"].values():
        assert len(summary["counts"]) == 112 and len(summary["tests"]) == 103
        assert len(summary["diagnostics"]) == 14
        assert summary["first"]["all"]["strict"] == sum(
            summary["first"][k]["strict"] for k in p.PAIRS
        )
        for k, test in summary["tests"].items():
            assert len(test["lower"]) == (2 if k.endswith(".margin") else 1)
            assert len(test["panels"]) == 4
            assert test["pass"] == (
                min(test["panels"] + test["lower"]) > test["threshold"]
            )
    for key, val in r["verdict"].items():
        assert val == all(g["verdict"][key] for g in r["groups"].values())
    assert not r["verdict"]["route"]
    with pytest.raises(ValueError, match="joint gate"):
        scan.reference(p.ROOT, next(iter(scan.PANELS)), 0)
    summary = figure.trio_context.main(p.ROOT)
    assert len(summary["hashes"]) == 12
    html = figure.render(p.ROOT, r)
    assert html == (p.ROOT / "trio.html").read_text()
    body = json.loads(html.split('type="application/json">')[1].split("</script>")[0])
    assert all(len(rows) == 96 for rows in body["rows"].values())
    assert body["context"] == summary["groups"]


@pytest.mark.parametrize("field", ["seed", "input", "blocks", "scores"])
def test_edits_must_match_sealed_inputs(field, monkeypatch):
    read = p.preflight.read

    def changed(path):
        entry = read(path)
        if path.name == "edit-0.json":
            if field == "scores":
                entry["results"][0]["scores"]["pass.proj.v"].pop()
            else:
                entry[field] = None
        return entry

    monkeypatch.setattr(p.preflight, "read", changed)
    with pytest.raises(ValueError):
        data.load(p.ROOT, "edit")
